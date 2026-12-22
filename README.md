# Muse Glimmer 1.5 on DGX Spark

Serve [Bzzimmy's uncensored Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored/tree/68330ef0ef16e86511b56b780a9f02885960f5d3) with [Meta's matching NVFP4 DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43). The native launcher targets **one GB10, Ubuntu arm64, Python 3.12, text only**. The checkpoint is modified; do not assume the original model's evaluation or safety results still apply. Review the model license and usage policy. Never grant model-generated commands unrestricted access to the host.

## Start and stop

Run as your normal user with the Spark driver, CUDA 13.x including CUPTI, Git, build prerequisites, enough space for the snapshots, exporter and signed cores, and a free GPU. The launcher lists missing packages rather than installing system software. Configuration in `.env` is literal, not shell code. See [.env.example](.env.example); environment variables take precedence. Keep local configuration and keys private.

```sh
./start.sh --dry-run
./start.sh
# In another terminal, after Hyperflare ready:
curl -sS http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-NVFP4-Uncensored","messages":[{"role":"user","content":"What is 27 times 31?"}],"reasoning_effort":"low","max_tokens":2048}'
./stop.sh
```

First use downloads the pinned tools and snapshots, verifies the file allowlist and hashes, tunes kernels and signs a local core. **Read Flare's publisher fingerprint and terms yourself.** The first launch stays attached for review; subsequent launches detach unless `FOREGROUND=1`. `scripts/prepare.sh` exports without serving. After setup, `HF_HUB_OFFLINE=1 PREPARE=0 ./start.sh` requires existing assets. `STATE_DIR` must be private (0700); it defaults to `$XDG_STATE_HOME/muse-glimmer-1.5-hyperflare` or `~/.local/state/muse-glimmer-1.5-hyperflare`. Do not share it: it contains signing material. A non-loopback listener requires `FLARE_API_KEY_FILE` (0600); use a trusted TLS proxy for network access. Benchmark locally, not through a public endpoint.

## Serving profiles

**Which profile should I use?** On the tested GB10, keep `control` for one person. For four concurrent conversations try `./start.sh --profile fixed64` with the server stopped. It delivered 86.70 vs 34.34 aggregate tok/s on the longer matched trial. To use only an existing control export, `./start.sh --profile adaptive` improves short four-client throughput without building another core. For eight concurrent requests, see the [SGLang comparison](#optional-sglang-comparison). These rates include reasoning and are not estimates of visible text speed. See [measurements and quality limits](BENCHMARKS.md) before changing a deployment.

Use `./start.sh --profile NAME` or `FLARE_PROFILE=NAME`. To change exports, stop first. `./start.sh restart --profile NAME` can replace a running server with an **already prepared** profile. An explicit `FLARE_CORE` overrides automatic selection and cannot be combined with a non-control profile. `PARALLEL=4` is the maximum; each request has a 262,144-token ceiling including its output. `CONTEXT=1114112` is the shared KV pool, not the context length of each request.

| Profile | Drafts | Shared verification rows | Policy | Prefill chunk |
|---|---:|---:|---|---:|
| `control` / `adaptive` | 15 | 16 | fixed / adaptive | 2048 |
| `fixed32` / `balanced` | 15 | 32 | fixed / adaptive | 2048 |
| `fixed64` / `wide` | 15 | 64 | fixed / adaptive | 2048 |
| `batch8` | 8 | 36 | fixed | 2048 |
| `prefill4k` / `prefill8k` | 15 | 16 | fixed | 4096 / 8192 |
| `native` | none | — | non-speculative | 2048 |
| `pdl` / `splitk` / `fp8` | 15 | 16 | fixed, experimental | 2048 |
| `tuned-window` / `projection` / `distilled` / `hidden` | 15 | 16 | fixed, control geometry | 2048 |
| `verify` / `dynamic` | up to 15 | 16 | fixed / adaptive, extra single-request widths | 2048 |
| `tree` / `w4a16` / `attn-kv` / `sampling` | up to 15 | 16 | separate experiments, control geometry | 2048 |
| `tree-adaptive` / `tree-async` / `stream` / `matched` / `matched-stream` | 15 | 16 | fixed, control geometry | 2048 |
| `tree-verify` / `tree-context` / `mlp-pipeline` / `scale-layout` | up to 15 | 16 | fixed, extra single-request widths | 2048 |
| `solo` / `swiglu` / `window` / `norm-rope` / `fused` | 15 | 16 | fixed, one slot | 256 |
| `calibrated` / `selector` | 15 | 16 | fixed, one slot, draft-only changes | 256 |

Adaptive variants use the same signed graphs with Flare's load-time verification switch. A full-width round needs one target row plus the proposed drafts per participating request. Adaptive verification can pack shorter prefixes; **capacity alone is not a throughput prediction**. The managed launcher records each distinct export separately by its graph settings, checkpoint, assistant, exporter and pinned build inputs. A failed export does not publish its record. Existing pre-profile control installs remain usable with the matching original pins. To roll back: `./stop.sh` then `PREPARE=0 ./start.sh --profile control`. Keep old cache entries and their companions intact.

The GPU can already reuse exact prompt prefixes. To experiment with additional retention, set `PREFIX_CACHE_MEMORY_GIB=2` or `PREFIX_CACHE_DISK_GIB=4` (each accepts 0–16; both default to zero). Memory shares the Spark's physical RAM; disk can persist sensitive prompt-derived state under `STATE_DIR/prefix-cache` after shutdown. Use distinct unpredictable `cache_salt` values across trust boundaries and a stable private salt for related turns. Disabling retention is not deletion of existing files.

For repeated documents with **different questions**, try `PREFIX_CACHE_WORK_PERCENT=20 PREFIX_CACHE_MEMORY_GIB=4 ./start.sh`. The first setting permits extra scheduler work for checkpoints at message boundaries (whole percentages 0–100, Flare default 5); it is not a cache-size limit or a guarantee of reuse. A larger allowance can cost cold prefill time. This helped `control` in the [8K pressure test](BENCHMARKS.md#prefix-reuse-and-eviction); it is not a new default. When combined with `fixed64` and a reduced KV pool, one exact-value check failed despite valid JSON. Changing the allowance requires restarting the service, not exporting another core.

### Experimental exports

These profiles require the **managed** exporter and a separate signed export each. They do not modify the installed packages or the original core. Budget storage and preparation time for **each** variant: in addition to separate core records they use separate compiler and kernel caches. All three keep the same NVFP4 weights and assistant.

- `pdl` passes the Triton Programmatic Dependent Launch compile option from [recipes #572](https://github.com/local-inference-lab/hyperflare-recipes/pull/572). This is not proof that every kernel used PDL.
- `splitk` adapts the standalone NVFP4 projection path from [recipes #491](https://github.com/local-inference-lab/hyperflare-recipes/pull/491) with a separately verified [FlashInfer b12x tree](https://github.com/local-inference-lab/flashinfer/tree/5990830efd47842b6bed3b24d2eed4a399116198). It fails export if no eligible projection binds persistent flags. This tests a **combined** kernel change, not just removal of a memset. First preparation needs network access for that tree unless already staged.
- `fp8` changes KV storage from BF16 to FP8 E4M3. Do not assume identical answers or a larger per-request context. Keep it separate from fidelity-sensitive workloads.

```sh
# With serving stopped, build only the candidate you want to test.
scripts/prepare.sh --profile pdl
PREPARE=0 scripts/benchmark-matrix.sh --profiles control,pdl,control --clients 1,4 --modes decode,quality --quick-quality
```

### Matched experiments on the tuned control

[Matched single-user results](BENCHMARKS.md#matched-single-user-trials) favor keeping `control`: both kernel experiments gained less than 1% in decode-only throughput and the assistant update was slower. The [SM121 replay](BENCHMARKS.md#sm121-projection-replay) reproduced the first token with matched kernels and normalization shapes, but the independent numerical check still fails.

These three opt-in exports keep the original four slots, prefill sizes, BF16 KV and autotuning policy. Set `PARALLEL=1` **at runtime** for the single-user comparison. Each profile has a separate core and kernel cache. On first export it copies matching local b12x tuning decisions, not compiled code; missing or incompatible decisions are tuned normally. Prepare `control` first if you want to reuse its choices.

- `tuned-window` stages live sliding-window keys and values together during eligible single-request verification. Other shapes keep the original staging.
- `projection` uses compact scale staging for the GB10 target MLP's 16-row NVFP4 gate/up and down projections. The microbenchmark below checks layer-zero BF16 outputs against control tactics at three input magnitudes and times four occupancy choices. It does not measure generation.
- `distilled` folds a rank-eight update into the assistant's BF16 successor table at export. It does not edit either checkpoint or add a model to the serving loop. The factors in `tools/distilled.json` are bound to the two revisions and the recipe. The separate fit command writes new factors to the path you supply; it does not install them.

```sh
# Stop serving first. Use a fresh path for each receipt.
scripts/projections.sh --receipt work/projections.json
scripts/projections.sh --profile w4a16 --receipt work/w4a16.json
scripts/prepare.sh --profile tuned-window
scripts/prepare.sh --profile projection
scripts/prepare.sh --profile distilled
PARALLEL=1 PREPARE=0 scripts/benchmark-matrix.sh --clients 1 --tokens 128 --reps 3 \
  --profiles control,tuned-window,projection,distilled,control
```

### Verification width and assistant projection

For one user, `verify` was about **2% faster** than `control` at both lengths in the [verification-width trial](BENCHMARKS.md#single-user-verification-and-assistant-results) and 1–2% faster in the [later comparison](BENCHMARKS.md#signed-single-user-results). It had the same one exact-value miss as `control` in the earlier trial; independent numerical parity remains open. Keep the default for normal use. To try the prepared export with serving stopped:

```sh
HF_HUB_OFFLINE=1 PREPARE=0 PARALLEL=1 ./start.sh --profile verify --no-scheduler-cost-cache
```

`verify` combines the compact 16-row projections, BF16 SwiGLU packing and live-window staging. It retains the original packed verification ladder and adds one-request graphs with 3 and 7 proposals (4 and 8 rows including the target token). `dynamic` uses **the same signed export** with Helios adaptive verification. It does not force a short round or replace the target sampler. `hidden` is a separate control-geometry export: a rank-four residual is folded into the assistant selector's BF16 hidden projection, not the target, codebooks or downloaded weights.

```sh
# Stop serving. Only two additional exports are needed for all three profiles.
scripts/prepare.sh --profile verify
scripts/prepare.sh --profile hidden
PARALLEL=1 PREPARE=0 scripts/benchmark-matrix.sh --clients 1 --tokens 128 --reps 2 \
  --profiles control,verify,dynamic,hidden,control --scheduler-detail --no-scheduler-cost-cache
```

`--scheduler-detail` reads counters between decode bursts, outside their timers. Look at `performance.excluded_warmup`, then each burst's `prometheus_delta`: compare `scheduler_by_reason` and the actual `speculative_by_batch_width` counts. Width is graph capacity, not accepted length. `--no-scheduler-cost-cache` is also available on `./start.sh`; it disables reading and writing saved graph costs for that launch, not in-process learning or KV reuse. It does not delete saved timings.

The matrix alone can try [Flare 0.7.8](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.8) with `--runtime 0.7.8`, `PREPARE=0` and `FLARE_BIN` pointing at an absolute, separately verified executable. Use the official Linux ARM64 archive (SHA256 `f7b773b5c28d26ab6cf3bef252b32572799f17ebad4dc5d2ef3c673c8e1d59b3`). The normal launcher, exporter and managed binary remain pinned to 0.7.7. Do not set the trial binary in `.env`.

### GB10 verification and sampling trials

These opt-in profiles keep the pinned runtime, target, assistant, BF16 KV and four-slot geometry. Each requires its **own signed export**. Use one active request to exercise the specialized verification paths. Profiles combine only the changes explicitly listed below.

**Keep `control` for general use.** In the [crossed GB10 trials](BENCHMARKS.md#signed-single-user-results), `tree` averaged 5.69% more throughput at 320 tokens, but the gain reversed in one seed group. Avoid `tree` for constrained JSON: median latency rose from 1.63 to 9.91 seconds and two of five exact-value checks failed. Neither `w4a16` nor `attn-kv` improved overall throughput. Use `sampling` only if you need a different sampling policy.

- `tree` uses up to four of the 16 rows for alternate continuations. On a primary rejection it couples the alternate with a draw from the target residual. A matching leaf can emit one extra token. The target attends to ancestors and the current node, and only the selected path is committed. Penalties disable branching. This export uses synchronous grammar delivery: constrained requests run one token at a time because masks for the primary chain cannot authorize an alternate continuation. Other graph shapes use chain verification. Compare emitted tokens **per round**, not accepted/advertised drafts: the denominator counts the primary chain, not all evaluated nodes.
- `w4a16` specializes the existing 16-row W4A16 attention projections, including matching assistant output projections. It does not convert the MLPs or the whole model to W4A16.
- `attn-kv` fuses Q/K normalization with rotary sliding-window staging or position-free global KV writes. It retains the native attention and gate.
- `sampling` lets requests set `top_k` from **1 to 64** and `top_p` from **0.01 to 1**. Defaults remain 64 and 0.95, temperature 1. The native sampler retains ties at the cutoff. This is a **policy change**, not a kernel speedup. Use `--top-k` and `--top-p` with the benchmark or behavioral qualification tools. The matrix rejects non-default values for other profiles; the client checks the advertised ranges before sending a request.

```sh
# With serving stopped, prepare only the profile(s) under test.
HF_HUB_OFFLINE=1 scripts/prepare.sh --profile sampling
PARALLEL=1 PREPARE=0 scripts/benchmark-matrix.sh --profiles sampling --clients 1 \
  --modes decode,quality --tokens 128 --sizes 1024,8192 --answer-tokens 1024 \
  --top-k 20 --top-p 1 --scheduler-detail --no-scheduler-cost-cache
```

### Adaptive trees and streaming projections

These four additional exports reuse the tuned control's decisions where applicable, not its compiled code. Prepare `control` first. In [crossed single-user trials](BENCHMARKS.md#adaptive-tree-and-streaming-results), **`tree-verify` was fastest on the longer mixed workload** (36.53 vs 32.96 tok/s). Most of the gain was in prose. It also restored speculative decoding for constrained JSON, but one of ten exact values was wrong. `verify` was more consistent on short requests and faster for code. Keep `control` as the default: the [independent numerical gate](BENCHMARKS.md#software-replay-of-the-first-position) still fails.

```sh
# With the signed export already prepared and serving stopped:
HF_HUB_OFFLINE=1 PREPARE=0 PARALLEL=1 ./start.sh --profile tree-verify --no-scheduler-cost-cache
```

- `tree-adaptive` changes the original `tree` planner, not the verification width. It ranks the first eight possible branches by estimated probability of reaching the parent times the strongest alternative's probability. It spends zero to four tail rows only when that value beats the estimated value of keeping each tail token and a 2% floor. This is a heuristic, not a learned acceptance predictor. Like `tree`, it uses synchronous grammar handling.
- `tree-async` adds asynchronous grammar delivery. The worker evaluates the primary drafts while the GPU verifies them. If **any** row has a parser mask, the masked primary result stands: a sibling cannot reuse that mask for its residual or bonus. One extra unused mask word distinguishes a parser allowing every vocabulary ID from no parser. This depends on the pinned Flare 0.7.7 worker; the matrix rejects a runtime comparison for these async exports.
- `tree-verify` adds the compact 16-row MLP kernels, SwiGLU packing and extra short graphs from `verify` to `tree-async`. The full tree uses its own attention; live-window staging is for eligible linear graphs only. This is not `dynamic`.
- `stream` changes the 16-row W4A16 attention weight loads and prefetch schedule, not the sampler or stored weights. Its offline study compares back-to-back launches, launches after writing or reading a 128 MiB buffer and rotation through more than three L2 capacities of distinct packed weights. Back-to-back does not guarantee cache residency. The rotation test reuses activations; it is not a full decoder.

```sh
# With serving stopped, choose only the profiles you need.
HF_HUB_OFFLINE=1 scripts/prepare.sh --profile tree-async
scripts/study.sh --profile tree-async --tokens 128 --receipt work/async-paths.json
scripts/projections.sh --profile stream --receipt work/stream-kernels.json
PREPARE=0 PARALLEL=1 scripts/benchmark-matrix.sh --profiles control,tree-async \
  --modes schema --seed 9187 --reps 5 --answer-tokens 1024 --no-scheduler-cost-cache
```

### Fixed-trajectory and context experiments

Use the [matched GB10 comparisons](BENCHMARKS.md#fixed-trajectory-and-context-results) to distinguish time per verification round from extra tokens accepted in a different generation. The [twelve-prompt replay](BENCHMARKS.md#twelve-prompt-fixed-replay) favored `verify`; neither the [scale cache](BENCHMARKS.md#m16-activation-scale-cache) nor [switching attention paths](BENCHMARKS.md#switching-between-native-and-tree-attention) improved overall throughput in its comparison. These experiments do not change `control`, either checkpoint or the runtime pins.

- `matched` and `matched-stream` pin the same assistant projection tactics. The second changes the **target** attention weight loads. Use the projection grids in each `scripts/profile.sh` report to check the dispatch before interpreting timings.
- `mlp-pipeline` tests the M16 gate/up and down projections against `verify`, including fused BF16 SwiGLU packing. Run `scripts/projections.sh --profile mlp-pipeline --receipt work/mlp.json` for a separate kernel comparison.
- `scale-layout` caches M16 activation scales in shared memory instead of reloading them for each output tile. The weights and quantizer are unchanged. Check `stage_budget`: the down projection trades one pipeline stage for the cache. With the service stopped, use `scripts/projections.sh --profile scale-layout --receipt work/layout.json` before `scripts/prepare.sh --profile scale-layout`. Compare the signed export to `verify`, not `control`, to isolate the MLP change.
- `tree-context` uses the asynchronous grammar handling of `tree-verify`, but places each alternate leaf in its logical attention column to match the compacted path. A request with `max_tokens` below 192 keeps a single chain. Larger budgets start on a chain too. After eight full-width rounds' worth of proposals the planner may spend rows on alternatives if the request is averaging **under four committed tokens per round**, excluding prefill. This is an online heuristic, not a prompt classifier. A chain still runs through the tree attention kernel. Use `scripts/study.sh --profile tree-context --tokens 208 --receipt work/paths.json` to inspect per-prompt eligibility and branching. It checks each prompt's first chain and first reroute, if any. The eager study admits 16 extra tokens so the last round need not be truncated.

The eager `tree-context` study labels `--tokens` below 176 as **chain-only** coverage. At 176 or above it requires at least one rerouted path. A contextual replay fails on any difference in selected logits, hidden or assistant output values, or a KV write mismatch. Check `path_coverage` in the receipt; neither mode tests every round.

`scripts/study.sh --profile tree-context --native-switch --trajectory-corpus extended --tokens 208 --reps 2 --receipt work/switch.json` compares two **offline** graph paths. Both plan a full-width proposal and read the primary length on the host. The switch arm runs just the native verifier for a chain or just the tree verifier for a branch. The comparator always runs the tree verifier. Use `--tokens 32` with a separate receipt for a chain-only run. Mixed coverage requires a reroute and a return from tree to native within a request. A workload can fail coverage even when both arms match their own eager executions: inspect `tree_to_native_returns` and `coverage_passed`. Match `routes` and `primary_lengths` to each repetition's `round_ms`. Different arms can generate different tokens. Timings include host synchronization. This is not a new signed serving profile.

With the server stopped, record one synthetic control run, then replay it under the other profiles. **Keep the trajectory private:** unlike aggregate receipts, it contains candidate token IDs, including rejected drafts. Use new output paths. This diagnostic does not need the signed exports.

```sh
scripts/study.sh --profile control --tokens 32 --reps 3 --record-trajectory work/inputs.json --receipt work/baseline.json
scripts/study.sh --profile verify --tokens 32 --reps 3 --replay-trajectory work/inputs.json --receipt work/fixed-verify.json
```

Add `--trajectory-corpus extended` to **both** commands and change both budgets to `--tokens 64` for twelve prompts: four code, four prose, two reasoning and two extraction. The default `original` retains the four-prompt recording format. Replay rejects a different corpus, budget, checkpoint or modified trace.

Replay also supports `control`, `mlp-pipeline`, `scale-layout`, `matched`, `matched-stream`, `tree-verify` and `tree-context`. Compare only the same `trajectory_sha256`. The CUDA events include metadata packing, the target forward and KV commit, **not** prefill, the assistant, sampling, branching, server scheduling or the client. Trees use a linear mask here. A separate untimed pass checks every row's logits against the natural control round. Any logit difference returns nonzero and leaves a diagnostic receipt. This tests an uncompiled single-lane CUDA graph with heuristic tuning, not the compiled service.

### Single-user experiments

These are opt-in **one-slot exports**, not switches for the original core. Use `PARALLEL=1` if `.env` sets a higher value. All use BF16 KV, 256-token prefill chunks, a two-graph speculation budget and heuristic kernel selection with autotuning off. Compare them to `solo` to isolate the change. Compare to `control` to decide whether to switch: it has different graph geometry, prefill and tuning even when limited to one request.

- `swiglu` packs the BF16-rounded SiLU product directly into the NVFP4 down projection. `window` stages both K and V for the live part of the sliding window during verification, including padding of the last page. `norm-rope` fuses Q/K normalization with rotary embedding and post-sublayer normalization with residual addition. `fused` combines these three, not the draft changes.
- `calibrated` adjusts only the proposal temperature (×0.85). `selector` instead adjusts 256 successor-codebook channels fitted to this uncensored target on eight separate synthetic prompts. It is a small assistant adapter, not a retrained 30B model. Both sample and verify with the modified proposal probabilities. Neither changes target sampling settings, target weights or the downloaded assistant.

```sh
# Stop serving first. Prepare just the profiles you want to try.
scripts/prepare.sh --profile solo
scripts/prepare.sh --profile window
PARALLEL=1 PREPARE=0 scripts/benchmark-matrix.sh --profiles control,solo,window,control \
  --clients 1 --modes decode --reps 3 --tokens 128 --seed 9187
PARALLEL=1 PREPARE=0 scripts/benchmark-matrix.sh --profiles control,solo,window \
  --clients 1 --modes quality --reps 1 --sizes 1024,8192 --answer-tokens 1024 --seed 9187
# After testing, use the existing default again:
PREPARE=0 ./start.sh --profile control
```

## Response quality

Use [Meta's recommended sampling](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4#best-practices): temperature 1.0, top-p 0.95, top-k 64. The original export fixes temperature at 1.0. A successful HTTP response does not mean a different requested temperature took effect. Check `GET /v1/models` → `flare.sampling_ranges`; Hyperflare reports clamps via `/metrics`, not the response. The readiness probe uses the core's defaults.

| Use | `reasoning_effort` | Initial `max_tokens` allowance |
|---|---|---:|
| Fast chat | `low` | 2048 |
| General | `medium` | 4096 |
| Coding | `high` | 8192 |
| Complex analysis | `xhigh` | 16384 |

These are test presets, not guaranteed optima. The template defaults to `xhigh` if omitted. `max_tokens` includes reasoning; `low` is not thinking-off. Both Flare 0.7.7 and 0.7.8 [rejected an explicit `thinking_token_budget`](BENCHMARKS.md#runtime-and-public-prompt-comparisons) with this recipe's recipient headers. Set `reasoning_effort` and allow space for the answer. A length stop with empty content can mean the model spent the entire allowance on reasoning.

## Measurement and qualification

See [BENCHMARKS.md](BENCHMARKS.md) for actual runs and their limits. `scripts/check-offline.sh` runs the CPU tests. GPU runs are opt-in and may take substantial time. Use an idle machine, a dedicated loopback port, no other clients, and new receipt paths. Private receipts belong under `work/`, not source control.

```sh
# With the managed service stopped, compare the same workloads and seeds.
scripts/benchmark-matrix.sh --profiles control,fixed32,balanced,adaptive,control --clients 1,4 --reps 3 --tokens 320
scripts/benchmark-matrix.sh --profiles fixed64,wide,batch8 --clients 1,4 --reps 3
scripts/benchmark-matrix.sh --profiles control,prefill4k,prefill8k --modes prefill --sizes 8192,32768,131072
PREFIX_CACHE_DISK_GIB=4 scripts/benchmark-matrix.sh --profiles control --modes cache --sizes 8192,32768 --reps 1
scripts/benchmark-matrix.sh --profiles control --modes reasoning --reps 1
scripts/benchmark-matrix.sh --profiles native,control --modes quality --reps 1 --output work/quality
scripts/qualify.sh --compare work/quality/01-native-quality.json work/quality/02-control-quality.json
scripts/qualify.sh --numerical --receipt work/numerical.json
```

The matrix holds the launcher lock, refuses to take over a running service, starts each requested profile in order, and stops its own process even if a measurement fails. It honors `PREPARE=0` to disallow exports; otherwise missing profiles are prepared automatically. Add `--dry-run` to print the schedule. `scripts/benchmark.sh` and `scripts/qualify.sh` target an already running server. Use `--help` for individual cases. Matrix records identify the selected profile and primary signed file. Do not compare different task mixes, sampling policies, or cached and uncached requests as equivalent.

Each matrix profile gets its own temporary disk cache when enabled; only that profile's restore launch reopens it. The index preserves completed rows and failed attempts, with `complete: false` for an interrupted schedule. Check **both** the row status and the receipt's checks. Receipts exclude transcripts and API keys. Optional telemetry may be unavailable; missing GPU memory readings on unified-memory hardware are not zeros.

- **Decode** uses the same four lanes at one and four clients, distinct cache salts, a warmup burst, and fixed generation lengths including reasoning. Aggregate throughput divides tokens by total active burst time including prefill and the slowest lane. It does not add per-stream rates. This workload measures speed, not completed answers.
- **Prefill** sizes prompts with the server tokenizer and checks actual prompt and cache counts. **Cache** measures repeated system prompts, changed questions, growing turns and isolated namespaces. Add `--cache-clients 4` for competing archives. A restored disk hit requires a positive NVMe restore counter after restart.
- **Reasoning** scores four short problems at the four allowance presets. First streamed output and first non-whitespace visible content are separate. Visible tokens are retokenized from the final text; they need not add up with reasoning tokens to total generation.
- **Schema** runs the same strict JSON case twice per seed on one Hyperflare client. One request has a fresh salt; the other reuses a single namespace primed outside the timed counters. Order alternates by seed. The receipt checks actual cache counts (zero vs positive), expected field types and exact answers separately. A valid object with the wrong station name still fails. The excluded prime has its own grade.
- **Schema suite** (`--modes schema-suite` in the matrix) compares the original station question against an explicit extraction instruction, plus four cases with decoys, nested fields, ordered arrays or arithmetic. Each has a separate primed namespace. Inspect `grading.by_case` for exact-value errors versus invalid structure, and `performance.pair_deltas` for reused minus fresh timings on confirmed pairs. Invalid structure, wrong values or missing cache evidence fail the run.
- **Behavioral qualification** grades exact answers, arithmetic, restricted integer formulas (never executing model code), schema-constrained JSON and a named tool call with exact local argument validation. Flare 0.7.7 rejects server-enforced `strict: true` for Glimmer's ATEM tool syntax. The long tasks test literal and paraphrased clues near the start, middle and end of a ledger, plus a two-lot lookup and sum. These are synthetic probes, not public benchmark scores. `--quick` skips the calendar and multi-hop tasks. `--compare` checks paired outcomes, not token identity or server attestation. SGLang uses plain JSON and skips the named tool and schema cases.
- **Numerical qualification** requires the local verified snapshot, idle GPU and managed exporter. It compares target-only, uncompiled BF16-KV forwards against a layer-streamed Transformers NVFP4 reference at every short position and at 2,048/4,096 tokens. It fails on nonfinite logits, any top-1 mismatch or cosine below 0.99. Use `--numerical-mode short` or `long` to isolate a failure. This does not validate compiled graph replay, the draft model or FP8 KV.

In Hyperflare prefill, cache and reasoning runs, `token_first_s` times the first generated token frame. `first_s` times the first text, reasoning or tool delta on either backend; `visible_s` waits for non-whitespace answer content. The fixed-length decode workload avoids extra token frames, reporting wall throughput and Hyperflare's own first-to-last token interval instead.

### Tool selection for an agent

`tools/tool_shortlist.py` provides a local, CPU-only `ToolShortlist(authorized_tools)`. Build it **after** applying permissions and rebuild it when the authorized definitions change. Pass `index.select(query, limit=6).tools` as the request's tools. It preserves schemas and relative order, keeps near ties and returns the full authorized catalog for weak matches. `limit=None` disables pruning. A shortlist can miss a needed tool; it neither grants permission nor validates or executes calls.

With a running loopback Hyperflare server, [compare a full catalog, shortlisting and model-initiated lookup](BENCHMARKS.md#agent-tool-selection):

```sh
scripts/tool-shortlist.sh --reps 2 --seed 9187 --tokens 512 --deferred --receipt work/catalog.json
```

This uses 35 synthetic definitions and 11 tasks per repetition. It grades exact names and typed arguments, parallel calls, and direct answers. `--deferred` adds a third arm: offer just `search_tools`, resolve at most one valid lookup locally, then present the selected definitions in a second request. Only discovery requests disable parallel calls. Multiple searches in a reply are rejected. No business action runs. Task costs include ranking and all model calls, with fresh cache salts even on the second turn. The paired deltas are for shortlist minus full only; compare successes, misses and cache evidence before interpreting latency. A saved receipt is not a quality pass.

### Offline diagnosis and profiling

Run one GPU job at a time, with serving stopped. Use new output paths. `study.sh` and numerical checks require the pinned local exporter and verified snapshots; they do not time a signed server. `profile.sh` requires Nsight Systems, a prebuilt, already trusted managed core, and anonymous loopback access. Keep traces private: they contain system paths and process metadata. Never benchmark throughput under the profiler.

- `scripts/study.sh --profile tree --tokens 128 --receipt work/tree-paths.json` counts reroutes and replays the first selected leaf of each prompt as a linear path through the same decoder. It checks logits and compares the committed and untouched target KV rows across all layers. Use `tree-adaptive`, `tree-async` or `tree-verify` to compare the leaf-count histograms and path checks. This runs without a grammar worker; use the signed schema benchmark for constrained requests.
- `scripts/precision.sh --positions --receipt work/positions.json` runs the independent software arithmetic replay on multiple short inputs and compares logits at each prefill position. It is diagnostic only. `scripts/qualify.sh --numerical --numerical-mode short --receipt work/short.json` still applies the original reference, top-1 and cosine requirements.
- `scripts/precision.sh --attention-replay --receipt work/attention.json` isolates causal attention on three short probes. `native_input_calibration` uses captured layer-zero Q/K/V to compare arithmetic choices. The checkpoint-only `candidate` changes rounding and normalization at layer zero; `softmax` applies that same change to all layers. Compare `stack` to `softmax` to isolate software K16 accumulation for QK and PV. Inspect exact differences, first divergent components, top-1 and cosine separately. None of these replays replaces numerical qualification.
- `scripts/precision.sh --receipt work/precision.json` compares native packed activations and same-input projections to software NVFP4 rounding, FP64 sums and four W4A16 arithmetic models. Separate first-token replays add the measured W4A16 geometry, staged W4A4 rounding and the 128-row centered normalization shape in turn. They read checkpoint weights independently, without feeding captured outputs back in. Check `same_input.w4a16_geometry_summary` for per-tactic differences and `logits.unchanged_strict_position_check` for the unmodified reference gate. A diagnostic match is not a numerical pass.

```sh
scripts/qualify.sh --numerical --numerical-mode trace --receipt work/first-row.json
scripts/qualify.sh --numerical --numerical-profile stable --receipt work/stable-numerical.json
scripts/qualify.sh --numerical --numerical-profile swiglu --receipt work/swiglu-numerical.json
scripts/study.sh --profile solo --tokens 128 --reps 2 --receipt work/solo-depth.json
scripts/study.sh --profile selector --tokens 128 --reps 2 --receipt work/selector-depth.json
scripts/study.sh --profile solo --distill work/fit.json --receipt work/training.json --tokens 128 --reps 2
scripts/study.sh --profile distilled --receipt work/distilled-depth.json --tokens 128 --reps 2
scripts/study.sh --profile solo --fit-hidden work/hidden-fit.json --receipt work/hidden-training.json --tokens 128 --reps 2
scripts/study.sh --profile hidden --receipt work/hidden-depth.json --tokens 128 --reps 2
scripts/profile.sh control work/control-trace
```

`trace` keeps the strict short gate and writes first-row comparisons for all 52 layers, one- and five-token references, an alternate activation-scaling calculation, prefill and forced position-zero decode. It also runs three one-token Transformers forwards with SM121 b12x projections, comparing centered RMSNorm on one row, padded rows and a fixed FP32 addition tree. The same-input study separates the reduction from scaling and casting against FP64. The trace compares activation bytes and projection outputs on identical inputs and records plan metadata and CUDA-event timings. `--numerical-profile stable` separately tests that tree on the uncompiled target without changing the Transformers reference. These paths share GPU kernel implementations with the runtime, not runtime buffers or outputs. Their results are diagnostic, **not** a replacement for the independent reference. `--numerical-profile` also accepts `norm-rope` and `fused` for ordinary short/long checks. The verify-only window kernel and draft changes require speculative runs.

`--distill` (successor table) and `--fit-hidden` (selector projection) use 64 synthetic training tasks and select an epoch on 16 disjoint validation tasks. Both learn only from reached shortlist decisions and give visible-answer decisions four times the weight. A fit writes a new artifact, never installs it. `--profile distilled` and `--profile hidden` use the revision-bound factors in `tools/distilled.json` and `tools/hidden.json` for fresh eager rounds. Use the signed matrix for throughput and quality. Validation overlap measures the original assistant's trajectories, not served acceptance. `proposal_costs` compares filtered proposal confidence with acceptance at reached positions and estimates break-even round cost for shorter prefixes of the **same** proposals; it does not measure latency or simulate a new trajectory.

`study.sh` follows full 15-proposal rounds until it reaches the token budget. `depth` conditions each position on reaching it. `phase` groups rounds by the recipient at round start; `reached_by_phase` attributes each decision to the committed header immediately before it. `survival` is a cumulative probability from the verifier, not an acceptance count. Use `--profile calibrated` for the temperature trial. Adding `--fit work/adapter.json` to the `solo` study reproduces the fit separately; it never installs the result. The exports use the reviewed, revision-bound `tools/selector.json`. `graphs.json` from `profile.sh` groups replay spans by graph, including startup and warmup; summed kernel durations can overlap.

## Optional SGLang comparison

Use the [Spark DFlash recipe](https://github.com/AdrianBinDC/Muse-Glimmer-1.5-30B-NVFP4-SGLang-DGX-Spark) with **the same modified target**, not its stock checkpoint. Requires Docker Engine 28+ on the local Unix socket, native ARM64, NVIDIA CDI GPU 0 (or `--gpu-mode gpus` for the legacy Docker runtime), and the verified files from `scripts/prepare.sh`. The launcher does not pull images. Check the image and its terms before running it.

```sh
./stop.sh
docker pull --platform linux/arm64 lmsysorg/sglang@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587
scripts/sglang.sh --profile c8 --dry-run
scripts/sglang.sh --profile c8 --wait-timeout 900
# In another terminal after SGLang ready:
scripts/benchmark.sh --backend sglang --mode decode --clients 4 --reps 3 --tokens 320 --seed 9187 --receipt work/sglang-c4.json
```

To test NVFP4 GEMM, append `--fp4-gemm-backend marlin` or `--fp4-gemm-backend flashinfer_cutlass` to the **server** command (default `auto`). The flag applies to eligible projections in both target and draft, not attention. The pinned image selects Marlin for Glimmer on GB10 in `auto`. Marlin keeps 16-bit activations; CUTLASS quantizes them for W4A4 layers. Check draft acceptance and task results as well as speed: this is not an arithmetic-preserving kernel swap.

Restart between runs, confirm the selected backend in startup output, warm up at 1,024 tokens, then use `scripts/benchmark.sh --backend sglang --mode prefill --sizes 8192,32768 --tokens 32 --reps 2 --seed 9187 --receipt work/cold.json` with a new path for each launch. `first_s` includes more than prompt processing; don't label it pure GEMM time. [CUTLASS shortened cold latency but missed one exact answer](BENCHMARKS.md#sglang-fp4-backends); keep `auto` unless your own checks support changing it.

The foreground server uses eight draft tokens, BF16 KV and FlashInfer. The pinned image supports `cache_salt` and reports cached tokens. Both backends must report zero reuse in every measured decode and cold prefill request; unknown counts fail those checks. `c1`, `c4` and `c8` select the server concurrency ceiling, not the number of benchmark clients. Stop with Ctrl+C in the launch terminal. It binds the host port to loopback **without an API key**. Use only on a trusted host: other containers on the default Docker bridge may reach it, and offline model loading does not block network egress. Only allowlisted, reverified snapshot files are mounted, read-only. Hyperflare credentials are not sent to SGLang.

## Provenance

Based on [Qwen4-hyperflare](https://github.com/Actu4l-Human/Qwen4-hyperflare/tree/c9124357aff5f890a7f926ece5286d0ea2575417), with [NVIDIA Hyperflare v0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/v0.7.7) and the draft [Glimmer NVFP4 recipe #571](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) at `971c64bc`. The upstream author reports incomplete numerical parity; the reference check and served behavioral tests answer different questions. Keep the production control pinned while testing alternatives.
