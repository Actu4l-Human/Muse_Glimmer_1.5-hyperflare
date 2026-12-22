"""Named GB10 experiments. Runtime-only verification changes share a signed export."""
from dataclasses import dataclass
import hashlib
import json
import os

import bootstrap
import branches
import depth
import gb10
import verification
from checkpoint import ASSISTANT, MODEL_ID
from single_user import VARIANTS
from tuned import INPUTS as TUNED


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

    @property
    def slots(self):
        return 1 if self.experiment in VARIANTS else MAX_ACTIVE

    @property
    def extra_widths(self):
        return self.experiment in ('verify', 'tree-verify', 'tree-context', 'mlp-pipeline', 'scale-layout')

    def flags(self):
        args = ['--gpus', '0', '--compile-workers', '2', '--max-concurrency', str(self.slots),
                '--prefill-chunk-size', str(self.chunk)]
        if self.slots == 1:
            # Freeze the heuristic policy across A/Bs instead of racing independent GEMM tactics.
            args.extend(['--speculative-graph-budget', '2', '--autotune-effort', 'off'])
        if self.extra_widths:
            args.extend(['--speculative-graph-budget', str(8 + len(depth.WIDTHS) - 2)])
        if not self.drafts:
            return [*args, '--no-mtp']
        args.extend(['--mtp-draft-tokens', str(self.drafts), '--no-mtp-adaptive-verification'])
        if self.rows != 16:
            args.extend(['--speculative-token-capacity', str(self.rows)])
        return args

    def exporter(self):
        if self.experiment == 'scale-layout':
            import layout_export
            return layout_export
        if self.experiment in verification.PROFILES:
            return verification
        if self.experiment in branches.PROFILES:
            return branches
        if self.experiment in gb10.OVERLAYS:
            return gb10
        if self.experiment in depth.INPUTS:
            return depth
        if self.experiment in TUNED:
            import tuned
            return tuned
        import experimental
        return experimental

    def fingerprint(self):
        values = dict(args=self.flags(), model=MODEL_ID, assistant=ASSISTANT.revision,
                      hyperflare=bootstrap.HYPERFLARE, recipes=bootstrap.RECIPES,
                      inputs=bootstrap.INPUTS, ignition=os.getenv('IGNITION_BIN') or 'managed')
        if self.experiment:
            values['experiment'] = self.experiment
            values['implementation'] = self.exporter().identity(self.experiment)
        payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()


CONTROL = Profile()
PROFILES = {
    'control': CONTROL,
    'adaptive': Profile(adaptive=True),
    'verify': Profile(experiment='verify'),
    'scale-layout': Profile(experiment='scale-layout'),
    'dynamic': Profile(experiment='verify', adaptive=True),
    'hidden': Profile(experiment='hidden'),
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
    **{name: Profile(experiment=name) for name in TUNED},
    **{name: Profile(experiment=name) for name in gb10.OVERLAYS},
    **{name: Profile(experiment=name) for name in branches.PROFILES},
    **{name: Profile(experiment=name) for name in verification.PROFILES},
    **{name: Profile(chunk=256, experiment=name) for name in VARIANTS},
}
