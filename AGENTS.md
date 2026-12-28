# AGENTS.md

## Project Overview

`Muse_Glimmer_1.5-hyperflare` prepares, locally signs, serves, and benchmarks **Muse Glimmer 1.5 30B NVFP4 Uncensored** (`Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored` @ `68330ef0`) paired with **Meta's NVFP4 DFlash2 assistant** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd`) on a single **NVIDIA DGX Spark (GB10 / SM121, Ubuntu `aarch64`, Python 3.12, text-only)**.

The managed stack uses Hyperflare 0.7.11 (`bf94837e`) and recipes `92d9f7f3`. Ignition exports the core. The native Rust `flare` server listens at `127.0.0.1:8888/v1` by default. **Re-export and requalify on Spark before switching clients.** The 0.7.7 results in `BENCHMARKS.md` do not qualify this stack.

## Where changes belong

- Keep the shared `hyperflare-template` core byte-for-byte consistent with `template.lock`. Change the core upstream, then sync with `tools/template_sync.py`. Do not hand-edit the lock. Keep Muse changes under `model/` or in `README.md`, `BENCHMARKS.md`, `AGENTS.md` and `.env.example`.
- `start.sh` and `stop.sh` load `scripts/config.sh` and run `tools/service.py`. `scripts/prepare.sh` handles export, locking and publication. `tools/toolchain.py` builds the shared patched runtime under `work/tools/` and installs Ignition in `work/tools/exporter-0.7.11-glimmer`.
- `model/stack.json` pins releases, patch stacks and `requirements/uv.lock`. `scripts/config.sh` resolves `FLARE_VERSION` once. Use `STACK_RELEASE` for the exporter, runtime and core marker. The pinned recipe loads the verified draft from `<view>/assistant/` without a local draft patch. Export BF16 KV except for the explicit `fp8` profile.
- `model/config.sh` selects the profile. `model/prepare.sh` supplies export settings and verified assets. `model/launch.py` adds serving checks, configuration and arguments. Use the root entrypoints, not these hooks directly.
- `model/tools/` contains `glimmer_stack.py`, `glimmer_checkpoint.py`, `glimmer_prepare.py`, `profiles.py`, `glimmer_client.py`, the experiments, kernels, fitted factors and studies. `model/tests/` contains their CPU tests.
- `model/scripts/` contains `benchmark.sh`, `benchmark-matrix.sh`, `qualify.sh`, `study.sh`, `precision.sh`, `projections.sh`, `profile.sh`, `tool-shortlist.sh` and `sglang.sh`. See `README.md` for workloads and prerequisites. Keep the original measurements and their limitations in `BENCHMARKS.md`.

## Commands

### Offline CPU Checks (No GPU, Weights, or Running Server Needed)

```bash
# Check the core lock, stack input digests, shell syntax and both test trees.
scripts/check-offline.sh

# Run a specific model test module.
PYTHONPATH=tools:model/tools:model/scripts python3 -B -m unittest discover -s model/tests -p 'test_qualify.py' -v
```

### Serving, Export & Benchmarking (DGX Spark GB10, Linux `aarch64`, Python 3.12)

```bash
# Preview launch plan without downloading or writing state
./start.sh --dry-run
FLARE_PROFILE=fixed64 ./start.sh --dry-run
DRY_RUN=1 FLARE_PROFILE=control scripts/prepare.sh

# Prepare a signed core without serving (with server stopped)
FLARE_PROFILE=control scripts/prepare.sh

# Start, restart (for an already-prepared profile), and stop the managed server
./start.sh
FLARE_PROFILE=adaptive ./start.sh restart
./stop.sh

# Schedule a profile matrix (server must be stopped; add --dry-run to preview schedule)
model/scripts/benchmark-matrix.sh --dry-run --profiles control,fixed32,adaptive --clients 1,4

# Benchmark or qualify an already-running loopback server (always pass a new --receipt path)
model/scripts/benchmark.sh --mode decode --clients 1 --reps 3 --tokens 128 --receipt work/decode.json
model/scripts/qualify.sh --quick --receipt work/qualify-quick.json
model/scripts/tool-shortlist.sh --reps 2 --seed 9187 --tokens 512 --deferred --receipt work/tools.json
```

Run `scripts/check-offline.sh` after editing scripts or Python modules. For patch changes, run `python3 scripts/check-patches.py` against the pinned sources. Pass `--hyperflare DIR --recipes DIR` to use local clones instead of fetching them. Offline checks do not verify GPU export, readiness, capacity, accuracy or performance.

## Conventions & Safety Invariants

- **Literal `.env` parsing:** `scripts/config.sh` parses `.env` without `source` or `eval`. Keep `.env` private (0600). Shared keys live in `scripts/config.sh` and Muse keys in `model/env-keys.txt`. Use absolute paths for `STATE_DIR`, `HF_CACHE` and `CUDA_HOME`.
- **Serving limits:** Use `FLARE_PROFILE` for launch and preparation, `SCHEDULER_COST_CACHE=0` for fresh scheduler costs and `DRY_RUN=1` to preview preparation. `CONTEXT` defaults to the shared maximum of 1048576. `PARALLEL` cannot exceed 4. Use 1 for one-slot profiles such as `solo`.
- **Profile fingerprinting:** `model/tools/profiles.py:Profile.fingerprint()` covers export flags, checkpoint revisions, release pins, build inputs and experiment implementation digests. Include any changed overlay or kernel in its `identity()` so distinct exports cannot share a cached signed core. Never relabel a 0.7.7 exporter, marker or fitted artifact as a 0.7.11 result.
- **Asset and archive security:** `tools/assets.py` restricts HTTPS downloads, disables ambient proxy credentials, bounds download and extraction sizes and checks SHA-256 digests for `uv` and Rust archives. Preserve those guards and the target and assistant checks in `model/tools/glimmer_checkpoint.py`.
- **Private state & receipt hygiene:** `STATE_DIR` (`0700`) holds private development signing keys and `trust.toml`; non-loopback `HOST` requires `FLARE_API_KEY_FILE` (`0600`). Benchmark/qualification receipts write to fresh paths under `work/` (gitignored) and omit raw conversation transcripts and keys (except explicit `--record-trajectory` traces, which must stay private).
