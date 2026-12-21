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

## Response quality

Use [Meta's recommended sampling](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4#best-practices): temperature 1.0, top-p 0.95, top-k 64. The original export fixes temperature at 1.0. A successful HTTP response does not mean a different requested temperature took effect. Check `GET /v1/models` → `flare.sampling_ranges`; Hyperflare reports clamps via `/metrics`, not the response. The readiness probe uses the core's defaults.

| Use | `reasoning_effort` | Initial `max_tokens` allowance |
|---|---|---:|
| Fast chat | `low` | 2048 |
| General | `medium` | 4096 |
| Coding | `high` | 8192 |
| Complex analysis | `xhigh` | 16384 |

These are test presets, not guaranteed optima. The template defaults to `xhigh` if omitted. `max_tokens` includes reasoning; `low` is not thinking-off. Don't rely on `thinking_token_budget` with this recipe's recipient headers on Flare 0.7.7. Distinguish a length stop with empty content from an incorrect answer.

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
- **Behavioral qualification** grades exact answers, arithmetic, restricted integer formulas (never executing model code), schema-constrained JSON and a named tool call with exact local argument validation. Flare 0.7.7 rejects server-enforced `strict: true` for Glimmer's ATEM tool syntax. The long tasks test literal and paraphrased clues near the start, middle and end of a ledger, plus a two-lot lookup and sum. These are synthetic probes, not public benchmark scores. `--quick` skips the calendar and multi-hop tasks. `--compare` checks paired outcomes, not token identity or server attestation. SGLang uses plain JSON and skips the named tool and schema cases.
- **Numerical qualification** requires the local verified snapshot, idle GPU and managed exporter. It compares target-only, uncompiled BF16-KV forwards against a layer-streamed Transformers NVFP4 reference at every short position and at 2,048/4,096 tokens. It fails on nonfinite logits, any top-1 mismatch or cosine below 0.99. Use `--numerical-mode short` or `long` to isolate a failure. This does not validate compiled graph replay, the draft model or FP8 KV.

In Hyperflare prefill, cache and reasoning runs, `token_first_s` times the first generated token frame. `first_s` times the first text, reasoning or tool delta on either backend; `visible_s` waits for non-whitespace answer content. The fixed-length decode workload avoids extra token frames, reporting wall throughput and Hyperflare's own first-to-last token interval instead.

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

The foreground server uses eight draft tokens, BF16 KV and FlashInfer. The pinned image supports `cache_salt` and reports cached tokens. Both backends must report zero reuse in every measured decode and cold prefill request; unknown counts fail those checks. `c1`, `c4` and `c8` select the server concurrency ceiling, not the number of benchmark clients. Stop with Ctrl+C in the launch terminal. It binds the host port to loopback **without an API key**. Use only on a trusted host: other containers on the default Docker bridge may reach it, and offline model loading does not block network egress. Only allowlisted, reverified snapshot files are mounted, read-only. Hyperflare credentials are not sent to SGLang.

## Provenance

Based on [Qwen4-hyperflare](https://github.com/Actu4l-Human/Qwen4-hyperflare/tree/c9124357aff5f890a7f926ece5286d0ea2575417), with [NVIDIA Hyperflare v0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/v0.7.7) and the draft [Glimmer NVFP4 recipe #571](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) at `971c64bc`. The upstream author reports incomplete numerical parity; the reference check and served behavioral tests answer different questions. Keep the production control pinned while testing alternatives.
