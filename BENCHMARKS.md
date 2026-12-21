# Muse Glimmer 1.5 performance and qualification

Measured on a single NVIDIA GB10 (SM121, Linux arm64) with [Bzzimmy's 30B NVFP4 Uncensored revision `68330ef0`](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored/tree/68330ef0ef16e86511b56b780a9f02885960f5d3), [Meta's NVFP4 assistant `29586efd`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43), [Hyperflare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/v0.7.7) and [Glimmer recipe `971c64bc`](https://github.com/raphaelamorim/hyperflare-recipes/tree/971c64bc9a9156ecff6aa380c1b6b9014285cf42). These are local measurements, not results for the stock model or estimates from other machines. See [README](README.md) for launch, privacy and rollback instructions.

## What to use

Keep the existing uncensored weights, BF16 KV, 2,048-token prefill and `control` as the single-user default. **`fixed64` is the best tested Hyperflare compromise for four simultaneous users.** It more than doubled aggregate throughput on two matched workloads while retaining single-stream performance and passing the served checks. `adaptive` trades some of that gain for no re-export. For eight clients, the separate SGLang backend offered higher aggregate capacity but took longer on cold prompts.

These are fixed-budget throughput tests, not completed answers per second. On the original mixed prompts no tested single-stream setting reached the 50 tok/s mixed or 60 tok/s coding targets. No four-client profile sustained 100 tok/s on that original mix, and no cold 128K run reached the 70 s goal. Identical 8K repeats easily beat the 50% latency-reduction target. **Numerical parity is still open**, so the experiments did not replace the default.

## Verification capacity

```sh
scripts/benchmark-matrix.sh --profiles control,fixed32,balanced,adaptive,fixed64,wide,batch8,control \
  --clients 1,4 --reps 3 --tokens 128 --seed 9187
```

Each cell below covers 12 requests: three repetitions of the same four mixed code/prose prompts run serially or as simultaneous bursts. One warmup burst per cell is excluded. Each request generates the full budget, including reasoning, with EOS ignored. Throughput = total generated tokens / sum of burst wall times, including prompt processing and the slowest client. The four-client range is the minimum and maximum of the three repetition rates, not a confidence interval. Code and prose rates are pooled *serial* rates over only that domain's requests.

| Profile | 1 client tok/s | Code | Prose | 4 clients aggregate tok/s | 4-client range | 4-client tokens/speculative replay |
|---|---:|---:|---:|---:|---:|---:|
| control (first) | 43.84 | 53.89 | 36.96 | 44.24 | 42.51–47.08 | 4.06 |
| fixed32 | 42.90 | 52.68 | 36.18 | 69.36 | 66.40–71.24 | 6.90 |
| balanced | 42.89 | 53.05 | 35.99 | 95.95 | 94.93–97.72 | 10.09 |
| adaptive | 43.12 | 52.76 | 36.46 | 87.85 | 86.52–90.02 | 9.18 |
| fixed64 | 43.22 | 53.12 | 36.43 | 98.39 | 97.27–99.73 | 10.96 |
| wide | 42.54 | 51.59 | 36.20 | 93.60 | 90.36–95.89 | 10.30 |
| batch8 | 37.08 | 42.57 | 32.84 | 98.63 | 96.12–101.62 | 10.51 |
| control (repeat) | 43.61 | 53.28 | 36.92 | 44.68 | 43.06–47.69 | 4.12 |

All 192 timed requests used uncached prompts and reached the cap. Hyperflare reported zero sampling clamps at temperature 1.0, top-p 0.95 and top-k 64. Effort was `low`; no host/disk prefix retention. Peak sampled temperature was 72 °C. Dedicated framebuffer and memory-clock readings were unavailable on this unified-memory device. Temperature and clock samples describe the run; they are not a power-controlled experiment.

The 16-row fixed control spent 367 of 375 four-client speculative replays on batch-capacity-one graphs. `fixed64` spent 96 of 139 on batch-capacity-four graphs. The counters describe **graph capacities**, not an assertion that every lane was live. Actual emitted tokens per replay rose from 4.06 to 10.96, while mean GPU time per replay rose from 88.2 to 100.5 ms. This supports shared verification capacity as a bottleneck. `adaptive` can improve throughput without a new export. The small difference between `batch8` and `fixed64` is within the observed variation; shorter drafts cost single-stream throughput.

### Longer four-client confirmation

```sh
scripts/benchmark-matrix.sh --profiles control,fixed64,batch8 --modes decode \
  --clients 4 --reps 3 --tokens 320 --seed 16600
```

| Profile | Aggregate tok/s | Median repetition | Range | Accepted / proposed |
|---|---:|---:|---:|---:|
| control | 34.34 | 34.25 | 31.90–37.31 | 14.7% |
| fixed64 | 86.70 | 87.24 | 84.83–88.11 | 15.2% |
| batch8 | 84.24 | 82.79 | 82.66–87.43 | 24.1% |

All 36 timed requests had zero prompt reuse, no sampling clamps and exactly 320 generated tokens. `fixed64` delivered **2.52×** the matched control and retained the higher single-stream rate in the short trial. The candidates' relative ordering is less important than their gain over control. Shortening drafts increased acceptance fraction but not sustained throughput. Neither this nor the shorter comparison cleared 100 tok/s in aggregate over all repetitions. Both the seed and output length changed between trials, so compare profiles **within** each trial.

## Cold prompt processing

```sh
for profile in control prefill4k prefill8k; do
  scripts/benchmark-matrix.sh --profiles "$profile" --modes prefill \
    --sizes 8192,32768,131072 --answer-tokens 32 --reps 2 --seed 9187
  scripts/benchmark-matrix.sh --profiles "$profile" --modes quality \
    --sizes 32768 --answer-tokens 1024 --reps 1 --seed 9187
done
```

Time from chat request to the first generated token frame, **not** first visible answer, in seconds. Cells show median (min–max) of two requests. The 18 prompts had the exact target token counts, zero cached tokens and no sampling clamps. Tokenizer sizing and server startup are excluded.

| Prefill chunk | 8,192 tokens | 32,768 tokens | 131,072 tokens | 128K input tokens / median seconds |
|---|---:|---:|---:|---:|
| 2,048 | 4.08 (4.07–4.09) | 17.40 (17.37–17.43) | 90.29 (90.22–90.35) | 1,452 |
| 4,096 | 4.88 (4.67–5.10) | 19.93 (19.87–19.99) | 93.03 (88.89–97.18) | 1,409 |
| 8,192 | 6.60 (6.53–6.68) | 22.95 (21.74–24.16) | 109.89 (99.15–120.64) | 1,193 |

Keep **2,048**. Even though one 4,096-chunk request was slightly faster at 128K, neither larger chunk improved the median at any size. The samples peaked at 85 °C; median SM clocks were 2,086–2,093 MHz. No variant met the sub-70-second 128K goal. The 32-token output budget measures startup, not answer quality.

In separate runs each profile passed **9/9** tasks with no blanks, errors or truncations. The literal, paraphrased and two-hop prompts were 32,759, 32,766 and 32,764 tokens on every profile. Both retrieval prompts passed at all three positions. This is a 32K behavioral check, not proof of retrieval quality at 128K.

## Prefix reuse and eviction

```sh
# Repeat with (memory,disk) in GiB set to (0,0), (4,0) and (0,4) separately.
CONTEXT=36864 PREFIX_CACHE_WORK_PERCENT=20 PREFIX_CACHE_MEMORY_GIB=4 PREFIX_CACHE_DISK_GIB=0 \
  scripts/benchmark-matrix.sh --profiles control --modes cache --cache-clients 4 \
  --sizes 8192 --reps 2 --answer-tokens 512 --seed 9187
```

Median time to first generated token, in seconds, over two isolated archives per setting. The shared KV pool was deliberately small to force eviction. A warm request repeats the exact prompt; a changed question reuses only its system document. The growing conversation includes the first answer. An independent salt must start cold. Four concurrent, distinct 8,192-token archives then compete with that just-warmed independent namespace.

| Tier | Cold | Warm | Changed question | Growing | Replay after pressure | Cached on replay |
|---|---:|---:|---:|---:|---:|---:|
| GPU only | 3.962 | 0.134 | 3.964 | 0.141 | 3.965 | 0 |
| 4 GiB DRAM | 3.964 | 0.135 | 0.148 | 0.145 | 0.015 | 8,192 |
| 4 GiB disk | 3.950 | 0.134 | 0.184 | 0.141 | 0.044 | 8,192 |

All 66 answers and prepared lengths were correct. All six isolated requests were cold. Identical repeats reused 8,190 tokens. The **GPU-only cache gate failed**: both changed questions missed. Both additional tiers reused 8,170 tokens on each changed question and recorded one corresponding host restore per post-pressure replay. Each replay in the separate disk restart test reused 8,190 tokens and incremented the NVMe counter (median 0.188 s vs 3.953 s priming). This is reuse of private state, not a claim about cold prompt speed.

At Flare's default 5% checkpoint-work allowance, the changed question missed on **all three** tiers (3.86–3.95 s) despite correct answers. That earlier trial used a different pre-pressure victim; the table above uses the immediately warm namespace throughout. The measured 20% setting plus bounded DRAM is worth trying for repeated documents. Memory competes with inference on GB10, and persistent cache contents can be sensitive. Neither tier is enabled by default.

### Combining `fixed64` and bounded DRAM

```sh
CONTEXT=36864 PREFIX_CACHE_WORK_PERCENT=20 PREFIX_CACHE_MEMORY_GIB=4 \
  scripts/benchmark-matrix.sh --profiles fixed64 --modes decode,cache,quality \
    --clients 4 --cache-clients 4 --sizes 8192 --reps 1 --tokens 128 --answer-tokens 1024 --seed 9187
```

The combined smoke test passed decode and cache checks. The changed question reused 8,170 tokens (0.142 s vs 4.253 s cold) and DRAM restored the victim after pressure. **Quality was 8/9**: the strict JSON object had the correct keys, count and boolean but missed the exact station name. Do not assume the separate optimizations preserve all task scores when combined.

A separate schema-only check ran seeds 9187–9191, one fresh salt per request, on both `control` and `fixed64` with default settings and with the small-pool/DRAM settings above. Default runs and `control` with DRAM met the exact check 5/5 each. `fixed64` with DRAM scored 4/5: one reply added “station” to the expected `Kestrel`. All 20 prompts were cold and all other fields passed. The seed of that miss differed from the combined smoke test; neither cache reuse nor a particular kernel is established as its cause.

## Reasoning cost

```sh
scripts/benchmark-matrix.sh --profiles control --modes reasoning --reps 1 --seed 9187
```

Four short, exact-answer problems per effort, one request at a time. The allowance includes reasoning and is a maximum, not a target. Time to first token includes hidden tokens; visible time waits for non-whitespace answer content. Rates use elapsed request time, excluding separate token-count calls.

| Effort | Ceiling | Correct | Median first token | Median first visible | Median reasoning tokens | Correct/min |
|---|---:|---:|---:|---:|---:|---:|
| low | 2,048 | 4/4 | 0.138 s | 2.10 s | 117 | 27.41 |
| medium | 4,096 | 4/4 | 0.135 s | 3.22 s | 231.5 | 13.35 |
| high | 8,192 | 4/4 | 0.135 s | 5.80 s | 375.5 | 8.23 |
| xhigh | 16,384 | 4/4 | 0.137 s | 8.54 s | 564 | 7.74 |

No blank or truncated answers. For these tasks, `low` was the clear latency choice. This small sample says nothing about the best effort for hard programming or extended reasoning. The [model's chat template](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored/blob/68330ef0ef16e86511b56b780a9f02885960f5d3/chat_template.jinja) defaults to `xhigh` when effort is omitted.

## Served behavioral qualification

```sh
scripts/benchmark-matrix.sh --profiles native,control,fixed64,batch8 --modes quality \
  --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187 --output work/behavior
scripts/qualify.sh --compare work/behavior/01-native-quality.json work/behavior/03-fixed64-quality.json
```

`glimmer-behavior-v2`, one seed, temperature 1.0 and `low` effort. Each profile passed all 12 tasks with zero blanks, truncations or request errors. The literal and paraphrased ledger tests recovered every requested value at all three positions. Prepared lengths including the separate ticket/lot sum tasks ranged from 1,007–1,019 and 8,170–8,190 tokens. The remaining tasks were exact output, arithmetic, calendar math, integer-function correctness, strict JSON and a named function call.

| Profile | Passed | Sum of chat wall times | Offered drafts | Regressions vs native |
|---|---:|---:|---:|---:|
| native | 12/12 | 123.8 s | 0 | — |
| control | 12/12 | 32.4 s | 2,865 | 0 |
| fixed64 | 12/12 | 32.3 s | 2,805 | 0 |
| batch8 | 12/12 | 36.0 s | 1,896 | 0 |

An initial probe with `strict: true` on a function failed on all four profiles: Flare returned HTTP 400 because Glimmer's ATEM syntax does not support strict function grammars. The supported test requires a named call with `finish_reason: tool_calls`, a call ID, the correct name and **exact** keys, types and values, checked locally. No tool is executed. JSON output still uses a server-enforced strict schema. Results measure task outcomes, not identical tokens or general model accuracy.

## SGLang comparison on the same uncensored checkpoint

The [pinned Spark image](https://github.com/AdrianBinDC/Muse-Glimmer-1.5-30B-NVFP4-SGLang-DGX-Spark) loaded all five verified target shards and the matching DFlash2 assistant. `scripts/sglang.sh --profile c8 --wait-timeout 900` used eight slots, an eight-token speculative block, BF16 KV, FlashInfer attention, Marlin FP4, a 524,288-token context setting and 0.70 static memory fraction. The service reported that fused KV materialization was unavailable for its quantized projection and fused selection required SM100. Startup and kernel tuning are excluded.

```sh
# Run against the dedicated SGLang server. Use a fresh private receipt path per run.
scripts/benchmark.sh --backend sglang --mode decode --clients 4 --lanes 4 \
  --reps 3 --tokens 128 --seed 9187 --receipt work/sglang-four.json
scripts/qualify.sh --backend sglang --sizes 1024,8192 --tokens 1024 \
  --reps 1 --seed 9187 --receipt work/sglang-quality.json
```

| Clients | Lanes per rep | Tokens | Aggregate tok/s | Median rep | Range |
|---|---:|---:|---:|---:|---:|
| 1 | 4 | 128 | 32.74 | 30.36 | 28.70–41.91 |
| 4 | 4 | 128 | 93.45 | 95.30 | 84.82–101.86 |
| 4 | 4 | 320 | 87.44 | 91.47 | 80.33–91.50 |
| 4 | 8 | 128 | 102.58 | 101.00 | 98.91–108.31 |
| 8 | 8 | 128 | 170.38 | 170.00 | 163.09–178.77 |
| 4 | 8 | 320 | 90.79 | 92.30 | 86.87–93.50 |
| 8 | 8 | 320 | 149.26 | 151.81 | 143.65–152.66 |

The 128-token runs used seed 9187; 320 used 16600. All 132 timed requests reported zero reuse and reached their exact budgets. Temperatures, top-p and top-k were requested as on Hyperflare; SGLang does not supply the same clamp evidence. Seeds do not imply bitwise reproducibility. On the original four lanes, the longer test was close to Hyperflare `fixed64`. **Do not compare eight clients on eight lanes to four clients on four lanes as a scaling ratio.** Holding the expanded mix fixed at eight lanes, one eight-way burst delivered 1.66× and 1.64× the throughput of two four-way bursts. This is a mixed uncensored workload, not the stock-model coding benchmark.

For cold prefill (`--mode prefill --sizes 8192,32768,131072 --tokens 32 --reps 2 --seed 9187`), compare the first streamed **text or reasoning delta** across engines, not Hyperflare-only token frames. Median times were 7.73 / 32.15 / 146.54 s on SGLang versus 4.17 / 17.50 / 90.37 s on Hyperflare control. Each had exact lengths and no cache reuse.

SGLang passed **11/11** tasks at 1K/8K and **8/8** with `--sizes 32768`, including every position and two-hop case. This backend used plain JSON, not the strict schema or named-tool cases. In the separate 8K cache exercise (`--mode cache --sizes 8192 --tokens 512 --reps 2 --seed 9187`), all answers were correct and private salts started cold. Identical repeats fell from 7.74 to 0.25 s and growing turns took 0.26 s. Both changed questions reused zero tokens (7.76 s), so that cache gate **failed**. This exercise did not add eviction pressure.

## Isolated kernel exports

```sh
for profile in control pdl splitk control; do
  scripts/benchmark-matrix.sh --profiles "$profile" --modes decode --clients 1,4 \
    --reps 3 --tokens 128 --seed 9187
  if test "$profile" != control; then
    scripts/benchmark-matrix.sh --profiles "$profile" --modes quality \
      --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187
  fi
done
```

Each export used the control's fixed 15 drafts, 16 verification rows and BF16 KV. The control manifest was identical before and after; the candidates each had their own manifest and freshly tuned kernels. Per-client counts and sampling match the short verification study. Values in parentheses show the range of three repetitions.

| Profile | 1 client tok/s | 4 clients aggregate tok/s | C1 verification request-rounds |
|---|---:|---:|---:|
| control (before) | 42.52 (40.84–45.04) | 43.41 (42.07–46.36) | 382 |
| pdl | 37.39 (34.70–39.82) | 39.22 (36.55–41.80) | 439 |
| splitk | 40.53 (34.99–44.92) | 41.83 (36.93–46.13) | 410 |
| control (after) | 42.27 (40.73–44.98) | 43.53 (42.13–46.62) | 384 |

Both candidates ran successfully, but neither improved overall speed. In particular, they needed more verification rounds for the same 1,536 serial output tokens. These are end-to-end results, not per-kernel timings. PDL is a compiler setting; split-K includes the pinned b12x changes as well as persistent flags. An interrupted first split-K decode was excluded and the complete test was run from the signed export.

Both experimental profiles passed **11/12** paired tasks, versus 12/12 for the native reference and original control. Both returned structured JSON with the right keys, count and boolean but missed the exact `station` value `Kestrel`. No API errors, blanks, truncations or retrieval misses. This is enough to reject promotion under this gate, not to assign a cause or estimate the general accuracy delta.

## Experimental FP8 KV

Use `--profiles fp8` with the same decode and quality commands as the kernel study, then the same cold prefill and 32K quality commands as the prefill study. This changes KV storage to E4M3 while keeping the NVFP4 target, assistant, 15 drafts, 16 rows and 2,048-token chunk. Both signed manifests verified. Flare reported these cache dimensions:

| Signed metadata | BF16 control | FP8 |
|---|---:|---:|
| Bytes per 128-token page | 1,703,936 | 851,968 |
| MiB per state row | 100 | 60 |
| Snapshot slots | 32 | 53 |
| Maximum sequence tokens | 262,144 | 262,144 |

The page payload halved, **not** total process memory. At 128 generated tokens, FP8 reached 40.52 tok/s serial (36.30–43.39) and 41.75 tok/s with four clients (36.38–45.49). All 24 decode requests were cold and unclamped. Median first-token times at 8K / 32K / 128K were 4.11 / 17.14 / 91.53 s, within 1.5% of the BF16 prefill trial. There was no consistent speed advantage.

FP8 passed 12/12 at 1K/8K and 9/9 at 32K, including the named call, exact JSON values and all retrieval positions. Those task scores are not a logit comparison. Use it only when cache storage matters; the numerical probe below covers **BF16**, not this export.

## Numerical reference

```sh
# Serving must be stopped. Use a new output path.
scripts/qualify.sh --numerical --receipt work/numerical.json
```

**The strict numerical gate failed (exit 1).** The verified checkpoint ran end to end with all logits finite. In the five-token incremental probe, the first position after a one-token prefill produced top-1 ID 2084 versus reference 2182 (cosine 0.980453; minimum required 0.99). Top-two margins were 0.25 and 0.8125 respectively. Positions 2–5 matched top-1 with cosine ≥0.993688. At position 5, single prefill and incremental decode agreed on ID 13796.

The long gate passed. Chunked prefill versus reference had cosine 0.998880 at position 2,048 and 0.997706 at 4,096. Single-chunk versus two-chunk prefill at 4,096 had cosine 0.999992. All three comparisons agreed on top-1.

The reference uses Transformers eager attention and checkpoint-prescribed NVFP4 projection arithmetic. The candidate uses target-only TP1 uncompiled forwards with BF16 KV. Neither DFlash2 nor a compiled experimental core was involved. The [upstream recipe](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) also reports open numerical parity. The probe does not identify the responsible operation, and correct answers on a behavioral suite cannot substitute for numerical parity.

## Applicability of upstream changes

- [Recipes #554](https://github.com/local-inference-lab/hyperflare-recipes/pull/554) uses EXL3 trellis weights for its SM121 wide projections and vocabulary head. Those kernels cannot consume this ModelOpt NVFP4 checkpoint as-is. The matching NVFP4 assistant, 15-draft baseline and top-64 sampling are already in use. Fused Q/K normalization and rotary position encoding are relevant operations, but the [pinned attention code](https://github.com/raphaelamorim/hyperflare-recipes/blob/971c64bc9a9156ecff6aa380c1b6b9014285cf42/hyperflare_recipes/recipes/muse_glimmer/attention.py) combines rotary sliding-window layers and position-free global layers. This study does not claim the EXL3 kernel results.
- [Hyperflare #1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113) concerns a new short request arriving **behind** an active decoder, not simultaneous bursts. Track that scheduler change separately when qualifying another runtime release. [#1264](https://github.com/NVIDIA/hyperflare-inference/pull/1264) targets model-generated reasoning delimiters; it does not establish a working hard reasoning cap for this pinned recipient-header frontend. Neither PR was applied to the serving binary.
