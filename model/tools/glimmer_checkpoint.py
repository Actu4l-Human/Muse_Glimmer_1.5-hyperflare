"""Pin the two Glimmer snapshots and expose only verified files to Ignition."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str
    files: dict[str, str]

    def directory(self, hub):
        return hub / ('models--' + self.repo.replace('/', '--')) / 'snapshots' / self.revision


# SHA-256 of the published files, not the names of the Hub cache blobs.
# The edits are already in the shards; abliteration_edit_nvfp4.safetensors is NOT a model shard.
TARGET = Snapshot('Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored', '68330ef0ef16e86511b56b780a9f02885960f5d3', {
    'README.md': 'a931da735171ef3d82fdbc5e5809b1b1b300d837abf8d261904aaecb5429776b',
    'LICENSE': 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30',
    'USAGE_POLICY.md': 'd04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af',
    'chat_template.jinja': 'ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3',
    'config.json': '9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e',
    'generation_config.json': '2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9',
    'hf_quant_config.json': '40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8',
    'model.safetensors.index.json': 'a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a',
    'tokenizer.json': 'c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d',
    'tokenizer_config.json': '69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f',
    'model-00001-of-00005.safetensors': '7296df0745980fa19f50040b17549a0059c993b38ff17763688c73852bae5364',
    'model-00002-of-00005.safetensors': '742fc5838d78c98d8c611a01953d7ba59f50a9ab4d40d1677eca1591446fdc96',
    'model-00003-of-00005.safetensors': '0620f68482b7a86b2f658cf169696093b9e4ece6fe8d0aed25ecb4cbc609bf87',
    'model-00004-of-00005.safetensors': '053c0ee3bed0668fe8c9d5af0eafebfef4bcfb016bcd6fb3752c0c0868553e8e',
    'model-00005-of-00005.safetensors': '331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b',
})
ASSISTANT = Snapshot('meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant', '29586efd3008f8df8f0c6fd573ec283e3cd85e43', {
    'config.json': 'f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53',
    'model.safetensors': 'afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe',
})
# Ignition signs the basename of the local checkpoint directory as model_id.
MODEL_ID = TARGET.repo.replace('/', '-') + '-' + TARGET.revision


def verify(path, expected):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'not a regular checkpoint file: {path}')
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'SHA-256 mismatch: {path}; move the damaged file aside before retrying')


def download(snapshot, hub, missing, ignition):
    if os.environ['HF_HUB_OFFLINE'] == '1':
        raise RuntimeError(f'{snapshot.repo} missing {missing[0]}; unset HF_HUB_OFFLINE to download')
    hf = ignition.with_name('hf')
    if not os.access(hf, os.X_OK):
        hf = shutil.which('hf')
        if not hf:
            raise RuntimeError('hf is required beside IGNITION_BIN or on PATH to download checkpoints')
    # Both snapshots are public. Do not pass private tokens to the downloader.
    env = dict(HOME=os.environ['HOME'], PATH=os.environ['PATH'], HF_HOME=str(hub.parent),
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1', PYTHONNOUSERSITE='1')
    subprocess.run([hf, 'download', snapshot.repo, *missing, '--revision', snapshot.revision,
                    '--cache-dir', hub], env=env, check=True)


def verified_view(snapshot, hub, view, ignition, *, extra=()):
    """Link the verified allowlist into view; extra names entries another call owns."""
    source = snapshot.directory(hub)
    missing = []
    for name, digest in snapshot.files.items():
        path = source / name
        if not path.exists() and not path.is_symlink():
            missing.append(name)
        else:
            verify(path, digest)
    if missing:
        download(snapshot, hub, missing, ignition)
        for name in missing:
            verify(source / name, snapshot.files[name])

    # Only link the allowlist. Extra indexes, Python and other cache files must
    # not change what the recipe loads, including on a subsequent export.
    if view.exists() or view.is_symlink():
        if (view.is_symlink() or not view.is_dir()
                or {p.name for p in view.iterdir()} - set(extra) != snapshot.files.keys()
                or any(not (view / name).is_symlink() or (view / name).readlink() != source / name
                       for name in snapshot.files)):
            raise ValueError(f'unexpected checkpoint view: {view}; move it aside before retrying')
    else:
        view.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=view.parent) as staging:
            ready = Path(staging) / 'view'
            ready.mkdir(mode=0o700)
            for name in snapshot.files:
                (ready / name).symlink_to(source / name)
            ready.rename(view)
    print(f'Verified {snapshot.repo}@{snapshot.revision}', flush=True)


def export_view(hub, view, ignition, *, drafts):
    """The directory Ignition exports. The pinned recipe loads a draft from <view>/assistant
    instead of downloading Meta's assistant, so a draft profile never touches the network."""
    verified_view(TARGET, hub, view, ignition, extra=('assistant',) if drafts else ())
    if drafts:
        verified_view(ASSISTANT, hub, view / 'assistant', ignition)
