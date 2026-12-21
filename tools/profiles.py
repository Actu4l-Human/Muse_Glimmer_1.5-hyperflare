"""Named GB10 experiments. Runtime-only verification changes share a signed export."""
from dataclasses import dataclass
import hashlib
import json
import os

import bootstrap
from checkpoint import ASSISTANT, MODEL_ID


MAX_ACTIVE = 4
# The only export made before profile-keyed records. Never reuse that record
# for a different recipe, dependency set, manual exporter, or graph geometry.
ORIGINAL = 'b7795c58a73e5bc8774488993c4322c729d63012d485c0e7a23c62c33cf42e6d'


@dataclass(frozen=True)
class Profile:
    drafts: int = 15
    rows: int = 16
    chunk: int = 2048
    adaptive: bool = False
    experiment: str = ''

    def flags(self):
        args = ['--gpus', '0', '--compile-workers', '2', '--max-concurrency', str(MAX_ACTIVE),
                '--prefill-chunk-size', str(self.chunk)]
        if not self.drafts:
            return [*args, '--no-mtp']
        args.extend(['--mtp-draft-tokens', str(self.drafts), '--no-mtp-adaptive-verification'])
        if self.rows != 16:
            args.extend(['--speculative-token-capacity', str(self.rows)])
        return args

    def fingerprint(self):
        values = dict(args=self.flags(), model=MODEL_ID, assistant=ASSISTANT.revision,
                      hyperflare=bootstrap.HYPERFLARE, recipes=bootstrap.RECIPES,
                      inputs=bootstrap.INPUTS, ignition=os.getenv('IGNITION_BIN') or 'managed')
        if self.experiment:
            import experimental
            values['experiment'] = self.experiment
            values['implementation'] = experimental.identity(self.experiment)
        payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()


CONTROL = Profile()
PROFILES = {
    'control': CONTROL,
    'adaptive': Profile(adaptive=True),
    'fixed32': Profile(rows=32),
    'balanced': Profile(rows=32, adaptive=True),
    'fixed64': Profile(rows=64),
    'wide': Profile(rows=64, adaptive=True),
    'batch8': Profile(drafts=8, rows=36),
    'prefill4k': Profile(chunk=4096),
    'prefill8k': Profile(chunk=8192),
    'native': Profile(drafts=0, rows=0),
    'pdl': Profile(experiment='pdl'),
    'splitk': Profile(experiment='splitk'),
    'fp8': Profile(experiment='fp8'),
}
