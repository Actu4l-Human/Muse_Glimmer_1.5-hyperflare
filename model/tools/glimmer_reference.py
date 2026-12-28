"""Read checkpoint tensors for the independent, layer-streamed GPU diagnostics."""
from hyperflare_recipes.reference.muse_spark import CheckpointReader
from safetensors import safe_open


class GlimmerReader(CheckpointReader):
    def read(self, name, extent=None):
        shard = self.manifest.tensors[name].shard
        with safe_open(self.manifest.snapshot / shard, framework='pt', device='cpu') as file:
            value = file.get_tensor(name) if extent is None else file.get_slice(name)[extent]
            # Pageable host-to-device copies can stall on GB10. Stage only the requested slice.
            return value.pin_memory().to(self.device, non_blocking=False)
