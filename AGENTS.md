# AGENTS.md

## Project Overview

`Muse_Glimmer_1.5-hyperflare` prepares, locally signs, serves, and benchmarks **Muse Glimmer 1.5 30B NVFP4 Uncensored** (`Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored` @ `68330ef0`) paired with **Meta's NVFP4 DFlash2 assistant** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd`) on a single **NVIDIA DGX Spark (GB10 / SM121, Ubuntu `aarch64`, Python 3.12, text-only)**.

It wraps **NVIDIA Hyperflare v0.7.7** (`Ignition` exporter + native Rust `flare` server on `127.0.0.1:8888/v1`) and provides reproducible profile matrices, tree/adaptive speculative verification experiments, numerical/precision replay harnesses, local agent tool-shortlisting (`ToolShortlist`), and an optional SGLang ARM64 container comparison harness.

## Directory & File Map

- `start.sh`, `stop.sh` — Bash entrypoints sourcing `scripts/config.sh` and invoking `tools/service.py start|stop`.
- `.env.example` — literal `NAME=value` configuration template (`.env` is gitignored; mode `0600`).
- `README.md` — serving profiles, sampling guidance, benchmark/qualification workflows, offline studies, and SGLang comparison instructions.
- `BENCHMARKS.md` — recorded GB10 throughput, cache, tree-verification, and numerical parity trials (do not fabricate or alter historical results).
- `patches/`
  - `glimmer-local-draft.patch` — local DFlash2 assistant patch on `hyperflare-recipes` PR #571 (`971c64bc`).
  - `hyperflare-prepare-deps.patch` — hash-verified ARM64 preparation dependency cleanup.
- `requirements/uv.lock` — frozen dependency lockfile for the managed Ignition exporter venv (`work/spark-0.7.7-971c64bc9a91/exporter`).
- `scripts/`
  - `config.sh` — literal `.env` parser (never executes `.env`), allowlist validation, `STATE_DIR` / `HF_CACHE` / `CUDA_HOME` checks, and `launcher_python` selection (`/usr/bin/python3.12` preferred).
  - `prepare.sh` — verifies pinned target + assistant snapshots and exports a signed core (`tools/service.py prepare`).
  - `check-offline.sh` — CPU-only validation (`bash -n` on `start.sh`, `stop.sh`, `scripts/*.sh`, plus `python3 -B -m unittest discover -s tools -p 'test_*.py'`).
  - `benchmark.sh` — benchmarks an already-running loopback Hyperflare or SGLang server (`tools/benchmark.py`).
  - `benchmark-matrix.sh` — manages server lifecycle under lock across multiple profiles/workloads (`tools/matrix.py`).
  - `qualify.sh` — behavioral and numerical qualification (`tools/qualify.py`).
  - `study.sh` — offline eager DFlash2/tree/trajectory/distillation studies (`tools/draft_study.py`).
  - `precision.sh` — offline SM121 arithmetic, position, and causal-attention precision replays (`tools/precision_study.py`).
  - `projections.sh` — offline GB10 M16 NVFP4 / W4A16 / streaming projection microbenchmarks (`tools/projection_study.py`).
  - `profile.sh` — Nsight Systems graph-replay profiler on an anonymous loopback managed export (`tools/graph_trace.py`).
  - `tool-shortlist.sh` — local CPU tool-ranking vs. full-catalog / deferred-lookup evaluation (`tools/tool_shortlist.py`).
  - `sglang.sh` — optional read-only Docker launcher for pinned ARM64 `lmsysorg/sglang` comparison (`tools/sglang.py`).
- `tools/`
  - Lifecycle & export: `service.py`, `prepare.py`, `bootstrap.py`, `assets.py`, `spark_prereqs.py`, `ready.py`, `checkpoint.py`, `profiles.py`.
  - Experimental overlays & kernels: `experimental.py`, `tuned.py`, `gb10.py`, `gb10_projection.py`, `gb10_w4a16.py`, `gb10_w4a16_study.py`, `stream_w4a16.py`, `w4a16_reference.py`, `matched_projection.py`, `mlp_pipeline.py`, `scale_layout.py`, `layout_export.py`, `live_window.py`, `live_window_kernel.py`, `norm_rope.py`, `norm_rope_kernel.py`, `attention_fusion.py`, `attention_fusion_kernel.py`, `branches.py`, `branch_policy.py`, `context_tree.py`, `tree_attention.py`, `tree_attention_kernel.py`, `tree_sampling.py`, `tree_verify.py`, `native_switch.py`, `verification.py`, `depth.py`, `sampling_policy.py`, `single_user.py`, `draft_adapter.py`, `distillation.py`.
  - Revision-bound fitted factors: `distilled.json`, `hidden.json`, `selector.json`.
  - Evaluation, client & tests: `client.py`, `benchmark.py`, `matrix.py`, `qualify.py`, `schema_suite.py`, `numerical.py`, `parity_trace.py`, `precision_study.py`, `precision_study_math.py`, `position_study.py`, `norm_study.py`, `attention_replay.py`, `draft_study.py`, `trajectory.py`, `tool_shortlist.py`, `hardware_reference.py`, `gpu_diagnostic.py`, `graph_trace.py`, `receipts.py`, `sglang.py`, and `test_*.py` (35 CPU-only `unittest` modules).

## Verified Commands

### Offline CPU Checks (No GPU, Weights, or Running Server Needed)

```bash
# Run Bash syntax validation and all 35 unittest modules under tools/
scripts/check-offline.sh

# Run a specific unit test module
python3 -B -m unittest discover -s tools -p 'test_service.py' -v
```

### Serving, Export & Benchmarking (DGX Spark GB10, Linux `aarch64`, Python 3.12)

```bash
# Preview launch plan without downloading or writing state
./start.sh --dry-run
./start.sh --dry-run --profile fixed64

# Prepare a signed core without serving (with server stopped)
scripts/prepare.sh --profile control

# Start, restart (for an already-prepared profile), and stop the managed server
./start.sh
./start.sh restart --profile adaptive
./stop.sh

# Schedule a profile matrix (server must be stopped; add --dry-run to preview schedule)
scripts/benchmark-matrix.sh --dry-run --profiles control,fixed32,adaptive --clients 1,4

# Benchmark or qualify an already-running loopback server (always pass a new --receipt path)
scripts/benchmark.sh --mode decode --clients 1 --reps 3 --tokens 128 --receipt work/decode.json
scripts/qualify.sh --quick --receipt work/qualify-quick.json
scripts/tool-shortlist.sh --reps 2 --seed 9187 --tokens 512 --deferred --receipt work/tools.json
```

There is no external linter, formatter, or package build step configured; always run `scripts/check-offline.sh` after editing scripts or Python modules.

## Conventions & Safety Invariants

- **Literal `.env` parsing:** `scripts/config.sh` parses `.env` without `source`/`eval`. Only variables allowlisted in `scripts/config.sh` and `.env.example` are accepted, and paths (`STATE_DIR`, `HF_CACHE`, `CUDA_HOME`) must be absolute.
- **Profile fingerprinting:** `tools/profiles.py:Profile.fingerprint()` hashes Ignition flags, target & assistant revisions, Hyperflare/recipe pins, bootstrap inputs, and experiment implementation digests. Any change to an experimental overlay or kernel must update its `identity()` so distinct exports never collide on a cached signed core.
- **Asset & archive security:** `tools/assets.py` enforces HTTPS host allowlists, disables ambient proxy credentials, bounds download/extracted byte sizes, rejects symlinks/path traversal, and verifies SHA-256 digests for `flare`, `uv`, and Rust archives. Preserve these guards.
- **Private state & receipt hygiene:** `STATE_DIR` (`0700`) holds private development signing keys and `trust.toml`; non-loopback `HOST` requires `FLARE_API_KEY_FILE` (`0600`). Benchmark/qualification receipts write to fresh paths under `work/` (gitignored) and omit raw conversation transcripts and keys (except explicit `--record-trajectory` traces, which must stay private).
