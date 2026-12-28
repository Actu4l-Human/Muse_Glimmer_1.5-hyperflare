# Muse Glimmer 1.5 performance and qualification

Measured on a single NVIDIA GB10 (SM121, Linux arm64) with [Bzzimmy's 30B NVFP4 Uncensored revision `68330ef0`](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored/tree/68330ef0ef16e86511b56b780a9f02885960f5d3), [Meta's NVFP4 assistant `29586efd`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43), [Hyperflare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/v0.7.7) and [Glimmer recipe `971c64bc`](https://github.com/raphaelamorim/hyperflare-recipes/tree/971c64bc9a9156ecff6aa380c1b6b9014285cf42). These are local measurements, not results for the stock model or estimates from other machines. See [README](README.md) for launch, privacy and rollback instructions.

**Historical results.** These measurements and recommendations predate the migration to Hyperflare 0.7.11 and recipes `92d9f7f3`. Commands below use the new paths and environment settings for reruns. They do not reproduce the old software stack. This checkout supports only 0.7.11. [Export fresh cores and repeat qualification on Spark](README.md#upgrading-an-existing-installation) before relying on any profile.

## What to use

Keep the existing uncensored weights, BF16 KV, 2,048-token prefill and `control` as the single-user default. [Try `verify`](README.md#verification-width-and-assistant-projection) for a small, repeatable speed gain on short requests and code. For longer prose, [try `tree-verify`](#adaptive-tree-and-streaming-results): it led the 320-token mixed test and restored speculative decoding for constrained JSON. This is not true of the older synchronous `tree` export. **`fixed64` is the best tested Hyperflare compromise for four simultaneous users.** It more than doubled aggregate throughput on two matched workloads while retaining single-stream performance and passing the served checks. `adaptive` trades some of that gain for no re-export. For eight clients, the separate SGLang backend offered higher aggregate capacity but took longer on cold prompts.

These are fixed-budget throughput tests, not completed answers per second. No tested single stream sustained 50 tok/s mixed. The coding subset cleared 60 tok/s in individual seed groups but not across both groups. No four-client profile sustained 100 tok/s on the original mix, and no cold 128K run reached the 70 s goal. Identical 8K repeats easily beat the 50% latency-reduction target. **Numerical parity is still open**, so the experiments did not replace the default.

The [matched single-user comparison](#signed-single-user-comparison) found no reliable serving gain from the new MLP pipeline, streaming loads or context gate over their respective comparators. `verify` won all 16 paired requests against the surrounding controls. `tree-verify` still varied sharply on short outputs. For JSON extraction, [explicit field boundaries](#extended-constrained-output-checks) helped more than changing the inference profile.

## Interpreting other GB10 reports

- The [DGX Spark forum](https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/719) links to the [Glimmer SGLang sweep](https://forums.developer.nvidia.com/t/393000). Its 53.1 tok/s at one client and **289.8 aggregate** at eight were for the **stock** target on greedy coding prompts with 512-token outputs. The [repository](https://github.com/AdrianBinDC/Muse-Glimmer-1.5-30B-NVFP4-SGLang-DGX-Spark) already supplies the image digest, eight drafts, BF16 KV, FlashInfer attention, 524,288-token limit and 0.70 static fraction used in our [separate comparison](README.md#optional-sglang-comparison). Its report of eight beating sixteen drafts is a concurrency result, not a reason to change Hyperflare's single-client depth. A [reply](https://forums.developer.nvidia.com/t/393000/2) suggests `flashinfer_cutlass` for SGLang prefill. It also lists a different image, draft count and memory fraction. Isolate the GEMM backend on the same image and cold prompt lengths before attributing any gain.
- The [whole-box agent test](https://forums.developer.nvidia.com/t/392949) reports 10.9% fewer prompt tokens and 53 → 20 tool-search trips over **36 tasks**. The 8,454 calls belong to separate decision-model tests. Shortlisting is relevant to clients with many deferred tools, not to the speed of a Glimmer verification round. Measure total task time, success and missed tools before adding another resident model. Keep permissions independent of retrieval scores.
- The [NemoChonk production report](https://forums.developer.nvidia.com/t/392992) separates cold prefill, long-context decode, aggregate capacity and per-stream speed. Its 550 tok/s at 96 streams is not a single-user rate, and its vLLM KV budget and Podman/systemd deployment are for a different model. No second model, daemon or network listener is needed to run the offline diagnostics.

## Expanded GB10 experiments

**The largest end-to-end saving came from [shortlisting tools](#agent-tool-selection), not changing a GPU kernel.** The [scale cache](#m16-activation-scale-cache) and [native switch](#switching-between-native-and-tree-attention) did not beat their comparators. [CUTLASS](#sglang-fp4-backends) improved SGLang cold latency but missed one answer. The new [attention replay](#multi-token-attention-arithmetic) reproduced layer zero, not the entire decoder.

### Twelve-prompt fixed replay

The [extended corpus](README.md#fixed-trajectory-and-context-experiments) kept the original four jobs and added four more code/prose jobs and four reasoning/extraction jobs. Input lengths were 187–211 tokens, seeds 9187–9194 and 16600–16603, with a 64-token stopping threshold. All four runs used **one** trajectory: 117 complete rounds, 778 committed rows, all **1,872** candidate rows checked against natural control logits. Each run included an untimed comparison and three timed passes (351 CUDA intervals). Times are target metadata, forward and KV commit only, in milliseconds.

| Run | Median (range) | Code | Prose | Reasoning | Extraction | Exact rounds |
|---|---:|---:|---:|---:|---:|---:|
| Opening control | 90.02 (89.76–101.74) | 90.00 | 89.97 | 89.95 | 90.11 | 117/117 |
| `verify` | 81.68 (81.27–91.70) | 81.63 | 81.78 | 81.65 | 81.76 | 117/117 |
| Closing control | 90.06 (89.71–101.09) | 90.15 | 90.02 | 90.08 | 90.02 | 117/117 |
| `scale-layout` (later replay) | 82.46 (81.99–93.44) | 82.44 | 82.48 | 82.31 | 82.60 | 117/117 |

`verify` beat both controls on **12/12 prompt medians** and cut pooled median target time by 9.27–9.31%. `scale-layout` took 0.96% longer than `verify` and lost all 12 prompt medians. No top-1 differences. This generalizes the four-prompt timing result to these inputs, not to an equivalent gain in the [signed service](#signed-single-user-comparison). It does not establish parity with Transformers.

### M16 activation-scale cache

`scale-layout` keeps the active activation-scale rows in shared memory for reuse across output tiles. `model/scripts/projections.sh --profile scale-layout --receipt work/layout.json` verified distinct dispatch and **30/30 bitwise BF16 matches**: five activation patterns on three real layers per shape. Each rotation exceeded three L2 capacities. Four warmups, then 21 shuffled CUDA-event samples per case. Times are median µs per projection (range). The stage counts come from the pinned shared-memory budget, not hardware counters. The down timing includes the cost of losing one pipeline stage.

| Shape | Cache bytes per block | AB stages | `verify` | `scale-layout` |
|---|---:|---:|---:|---:|
| Gate/up, K6656 N39936 | 6,656 | 4 → 4 | 665.60 (660.11–723.94) | 667.65 (661.91–719.55) |
| Fused down, K19968 N6656 | 19,968 | 4 → 3 | 338.21 (336.50–401.10) | 341.67 (339.23–359.51) |

The separate signed export started from 198 tuning decisions and captured 30 graphs. Run `PREPARE=0 PARALLEL=1 SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --profiles verify,scale-layout,verify --clients 1 --scheduler-detail --reps 1 --modes decode --tokens 128 --seed 9187` for each combination of 128/320 tokens and seeds 9187/16600. Same [single-user workload and timing definitions](#signed-single-user-comparison), no prefix cache. All 48 measured requests reached the limit with zero cache reuse and no sampling clamps; 42 reached visible content. Both in-process `timing_refresh` events at 128/9187 were retained. Measured GPU round counts matched across all three launches for each prompt; this does not certify identical outputs.

| Budget | Profile | Wall tok/s (launch range) | Server decode tok/s | GPU ms/round | Tokens/round |
|---:|---|---:|---:|---:|---:|
| 128 | `verify` | 42.01 (35.67–51.18) | 43.67 | 87.76 | 3.83 |
| 128 | `scale-layout` | 41.90 (35.60–50.89) | 43.51 | 88.07 | 3.83 |
| 320 | `verify` | 34.25 (31.54–37.50) | 34.65 | 88.40 | 3.06 |
| 320 | `scale-layout` | 34.21 (31.48–37.46) | 34.61 | 88.49 | 3.06 |

The cache won **5/16** paired requests against the mean of the surrounding `verify` times. Both profiles passed **9/9** behavioral checks at 1,024 tokens, including strict JSON and the named tool. Separate Nsight traces confirmed all 104 target MLP calls changed kernels, not the 21 draft projections. Across 18 launches of each common graph the median sum of target MLP time was 53.076 vs 53.048 ms. **No reliable service gain.**

### Switching between native and tree attention

The [native switch diagnostic](README.md#fixed-trajectory-and-context-experiments) runs one proposal graph followed by **one** verifier graph. Both arms pay for planning and host synchronization. The four original prompts matched their own eager traces but **failed mixed coverage** at 208 tokens: 30 reroutes and no returns from tree to native. The extended corpus repeated all four paths and added a natural return on the code job at seed 9191. No routing threshold changed.

At 32 tokens, all 36 switched rounds stayed native. At 208, every arm matched its own eager full logits, emitted IDs and committed KV, with two timed passes per prompt. The switch used 360 native and 326 branched rounds and rerouted 63 times. The comparator used 672 tree rounds, 306 branched, with 54 reroutes. Median synchronized round time was **96.29 ms always-tree vs 96.21 ms switched**. The native and branched subsets within the switch took 96.04 and 96.23 ms respectively.

The mixed switch emitted fewer tokens per round (3.666 vs 3.756) and lost overall: **37.75 vs 38.56 tok/s** in the offline loop. Final committed KV digests differed across modes on every prompt. These are different generations, not a fixed-work kernel comparison. The loops exclude prefill, can overrun the requested budget to finish a round and do not test a signed scheduler.

### Agent tool selection

The [catalog benchmark](README.md#tool-selection-for-an-agent) used the signed `control` with one client, fresh scheduler costs and no prefix cache. Eleven synthetic tasks twice, 35 authorized definitions, seed 9187, `low`, 512-token limit per call. Order rotated; all measured requests were cold, with no errors or retries. Costs include local ranking and all model turns, excluding warmup and the one-time 0.40 ms index build. No business action ran.

| Method | Exact tasks | Requests | Prompt tokens | Total seconds | Median seconds/task (range) |
|---|---:|---:|---:|---:|---:|
| Full catalog | 19/22 | 22 | 73,805 | 66.42 | 2.93 (2.22–3.93) |
| Local shortlist | 21/22 | 22 | 33,637 | 45.38 | 1.93 (1.37–3.50) |
| Model-initiated lookup | 21/22 | 42 | 39,847 | 69.69 | 3.25 (0.89–4.24) |

The local index retained **18/18 required tool selections**, kept near ties six times and fell back to all tools four times. It saved **54.4% of prompt tokens and 31.7% of task time** vs full. It was faster on 19/22 pairs; among the 19 pairs both got right, the median saving was 995 ms. Median ranking took 0.061 ms. Both shortlist methods chose a wrong function on one refund task even though the correct definition was available. Do not treat retrieval as permission or correct execution.

In a pilot that allowed parallel discovery, 12 replies requested multiple searches and failed the one-lookup contract (10/22 exact). The measured discovery arm above asks for one combined query and disables parallel calls **only** on that turn. The final selection still supports parallel calls. Local shortlisting avoided 20 of 42 model requests vs discovery with the same exact-task count. This small synthetic catalog is not a production accuracy guarantee.

### SGLang FP4 backends

Two fresh [SGLang `c8` launches](README.md#optional-sglang-comparison), one active client, same uncensored target and assistant. The server arguments confirmed explicit `marlin` then `flashinfer_cutlass`. The pinned Glimmer override picks Marlin in `auto`. Each launch had a separate 1,024-token warmup, then two cold requests per length with a 32-token output. All prompt counts were exact, all cache counts zero. Times are **seconds to first token**, not GEMM or server prefill time. Both samples are shown; the first 8K CUTLASS request was noticeably slower than the second.

| FP4 runner | 8,192 tokens | 32,768 tokens | Four 128-token requests, pooled tok/s | Drafts accepted / offered | Quick tasks |
|---|---:|---:|---:|---:|---:|
| Marlin | 7.803, 7.663 | 31.754, 31.717 | 31.16 | 336 / 1,225 | 6/6 |
| FlashInfer CUTLASS | 7.640, 5.956 | 25.284, 25.290 | 36.14 | 355 / 1,078 | 5/6 |

CUTLASS reduced median first-token latency by **12.1% at 8K** and **20.3% at 32K**. The subsequent short decode test was 16.0% faster end to end but used 154 verification rounds instead of 175. The switch affects eligible target and draft arithmetic: Marlin uses 16-bit activations while the CUTLASS W4A4 path quantizes them. It is not a like-for-like kernel timing. `model/scripts/qualify.sh --backend sglang --quick --sizes 1024 --tokens 512 --reps 1 --seed 9187` returned 1 on CUTLASS: the plain JSON had the right fields, count and boolean, but the wrong station. No errors, blanks or truncations. One seed and six cases cannot establish an accuracy difference. **Keep `auto`**; retest CUTLASS on representative long prompts before adopting it.

## Fixed-trajectory and context results

### Identical verification inputs

The [replay commands](README.md#fixed-trajectory-and-context-experiments) recorded four synthetic prompts (two code, two prose; seeds 9187–9190, 202–211 input tokens, 32-token stopping threshold). The 14 complete rounds committed **162** input rows; the last round can cross the threshold. Each run used the same candidate IDs, commit counts and trajectory digest. A separate untimed pass compared all **224** target rows, including rejected suffixes, with the natural `control` generation. Three timed replays per prompt yielded 42 CUDA event intervals per row below. Timers cover metadata, target forward and KV commit, **not** the assistant, sampler, prefill or server. These uncompiled TP1 graphs use heuristic plans, not the signed service's tuned plans.

| Profile | Median ms/round | Min–max ms | Rounds bit-identical to control | Top-1 differences / 224 |
|---|---:|---:|---:|---:|
| control, recording | 91.06 | 89.00–102.39 | 14/14 | 0 |
| verify | 82.36 | 80.75–94.61 | 14/14 | 0 |
| mlp-pipeline | 82.80 | 81.08–94.66 | 14/14 | 0 |
| matched | 91.43 | 89.45–106.38 | 0/14 | 3 |
| matched-stream | 89.29 | 88.03–104.50 | 0/14 | 3 |
| tree-verify | 81.41 | 80.00–93.77 | 0/14 | 7 |
| tree-context | 81.96 | 80.36–91.56 | 0/14 | 7 |
| control, closing replay | 91.66 | 89.51–107.48 | 14/14 | 0 |

`verify` cut median target time by **9.55–10.15%** against the two controls. This is not an end-to-end speedup. `matched-stream` reduced the median by 2.34% vs **`matched`**. Those two agreed bit for bit on all 14 rounds, as did `tree-context` and `tree-verify` with linear masks. Both pairs **failed** the natural control check and returned nonzero. The matched pair pins target splits as well as assistant tactics; the tree pair still uses tree attention on a chain. Neither comparison establishes equivalence to control. The [independent multi-position study](#independent-multi-position-replay) tests a separate prefill path.

### M16 MLP and selected branches

`mlp-pipeline` stages NVFP4 scales asynchronously on the two compact K512 MLP projections. Both paths used the same real weights rotated across three layers, exceeding three times the 24 MiB L2. Five activation patterns per layer and shape, including boundary impulses and fused SwiGLU on down, gave **30/30 bitwise BF16 matches**. After four warmups, 21 shuffled graph timings per case gave the following per-projection latencies:

| Projection | verify median (range), µs | mlp-pipeline median (range), µs | Change |
|---|---:|---:|---:|
| Gate/up, K6656 N39936 | 660.42 (658.09–718.43) | 662.13 (659.31–740.18) | +0.26% |
| Fused down, K19968 N6656 | 363.31 (333.83–432.43) | 376.57 (339.63–453.38) | +3.65% |

The new load path did not improve either median. The whole fixed target also took 0.54% longer than `verify` by median. Faster data movement in isolation cannot be assumed from the instruction choice.

In the initial `tree-context` implementation, moving a leaf into its accepted position changed one top-1 prediction on the first reroute at seed 9190, round 34. No KV write violations were observed. Moving the same key/value across a masked attention tile reproduced BF16 differences in three isolated cases. The contextual kernel now gives each candidate its own query tile and puts the leaf in its **logical** reduction column. All 160 relocation cases across paged and ring history matched exactly. Earlier tree profiles are unchanged comparators, not covered by that guarantee.

At a 32-token study budget, `tree-context` made no branches in 13 rounds. At 208, it branched in 150 of 153 eligible rounds, spent 541 rows on leaves and rerouted 20 times in 266 rounds (3.207 emitted tokens/round). One code prompt never branched. All **11 selected paths** across both budgets, including the previously failing reroute, matched linear replay through the same kernel on logits, hidden and assistant outputs, 90 accepted inputs and all 52 layers of committed and untouched KV. `tree-verify` rerouted 51 times in 250 rounds at 208 (3.324 tokens/round); its four sampled reroutes passed. These are different sampled trajectories, not exhaustive path or distribution checks. The eager harness admits 16 extra tokens to finish a round.

### Signed single-user comparison

Four new signed exports, each starting from the same 198 tuning decisions. `matched` and `matched-stream` had 28 graphs, `mlp-pipeline` and `tree-context` 30. One active client on four-slot exports, BF16 KV, 2,048 prefill, 15 drafts, low effort, temperature 1, top-p 0.95, top-k 64. Four matrices crossed 128 and 320 tokens with starting seeds 9187 and 16600. Each launch excluded one warmup, then made **one** pass over two code and two prose prompts. The second seed reversed candidate order; `control` ran first and last in every matrix. These are fewer repeats than in the [earlier adaptive tree sweep](#adaptive-tree-and-streaming-results); compare rates within each sweep.

All **32 launches, 128 measured requests and 28,672 output tokens** passed budget, zero cached prompt tokens and unclamped sampling checks. No saved scheduler costs, disk or RAM prefix cache. All measured speculative rounds used width 16. Sampled SM clock 2,093 MHz; peak 68 °C. Eight requests per candidate per length, 16 for control. Wall tok/s pools generated tokens including reasoning over total burst time, including prefill. Range is across launches. Code and prose use their own request times. Server decode excludes the first token; GPU time and emitted tokens per round use the measured speculative counters. All requests stopped at the limit; **111/128 reached visible content**. These are not completed-answer rates.

| Budget | Profile | Wall tok/s (range) | vs control | Code / prose | Server decode tok/s | GPU ms/round | Tokens/round |
|---|---|---:|---:|---:|---:|---:|---:|
| 128 | control | 41.65 (35.35–50.71) | — | 52.38 / 34.57 | 43.26 | 88.59 | 3.83 |
| | verify | 42.37 (35.98–51.53) | +1.74% | 53.48 / 35.09 | 44.03 | 87.03 | 3.83 |
| | mlp-pipeline | 42.25 (35.89–51.35) | +1.43% | 53.10 / 35.08 | 43.88 | 87.33 | 3.83 |
| | matched | 41.65 (35.33–50.71) | −0.01% | 52.43 / 34.54 | 43.22 | 88.67 | 3.83 |
| | matched-stream | 41.70 (35.41–50.70) | +0.12% | 52.53 / 34.57 | 43.29 | 88.53 | 3.83 |
| | tree-verify | 43.31 (41.65–45.12) | +3.99% | 54.22 / 36.06 | 45.04 | 86.38 | 3.89 |
| | tree-context | 41.14 (36.88–46.52) | −1.22% | 52.81 / 33.70 | 42.72 | 86.44 | 3.69 |
| 320 | control | 34.11 (31.33–37.53) | — | 57.26 / 24.29 | 34.50 | 88.94 | 3.07 |
| | verify | 34.80 (31.87–38.33) | +2.04% | 58.44 / 24.78 | 35.22 | 87.49 | 3.08 |
| | mlp-pipeline | 34.57 (31.75–37.95) | +1.37% | 58.00 / 24.63 | 34.98 | 87.78 | 3.07 |
| | matched | 34.01 (31.22–37.36) | −0.28% | 57.15 / 24.21 | 34.40 | 89.24 | 3.07 |
| | matched-stream | 34.00 (31.31–37.20) | −0.31% | 57.25 / 24.18 | 34.40 | 89.03 | 3.06 |
| | tree-verify | 38.49 (36.42–40.81) | +12.84% | 56.94 / 29.07 | 39.01 | 86.74 | 3.38 |
| | tree-context | 37.07 (33.53–41.45) | +8.69% | 54.79 / 28.01 | 37.55 | 86.89 | 3.26 |

- **`verify` beat the mean time of its two surrounding controls on 16/16 paired requests.** `mlp-pipeline` lost to `verify` by 0.30% and 0.66% at 128 and 320. It won just 1/16 pairs. `matched-stream` vs `matched` was +0.13% and −0.03%. Neither new kernel justified a switch.
- **`tree-verify` was best for longer prose**, +19.68% vs control there but −0.56% for code. The 320-token mix gained 9.12% and 16.16% in the two groups, using 9.32% fewer rounds and 2.48% less GPU time per round overall. At 128 the result swung from **−10.89% to +17.73%**. Even the two controls at 320/9187 differed (377 vs 380 rounds). A common seed is not a fixed trajectory.
- **`tree-context` did not reliably preserve the short path's performance.** Despite branching being disabled at 128, it still used different attention arithmetic than `control`. It lost to `tree-verify` by 5.01% at 128 and 3.68% at 320 overall. At 320 one request had no visible answer. Eligibility, branch use and the attention layout differ, so this does not isolate a routing-only effect.

Nsight was separate from throughput. For the most frequent graph, all seven profiles used the same 21 draft projection grids: five each with split-K 2/4/1/2 for QKV/output/gate-up/down and one vocabulary projection with split 1. Only `matched-stream` switched the 52 QKV/gate and 52 attention-output kernels **after** the draft walk to streaming. In the matched traces (18 launches each), the median of their per-launch sum fell **12.719 → 12.073 ms**, but the unchanged MLP also fell 55.832 → 54.073 ms. `control` attention took 12.183 ms. Trace variation is large enough to make a kernel-only attribution unsafe. The 104 compact MLP calls totaled 52.184 ms on `verify` vs 53.706 ms with the pipeline. `tree-context` ran 52 attention/merge pairs plus both sampling kernels, including when the planner was restricted to a chain.

### Extended constrained-output checks

With the same seven signed cores, the nine behavioral cases per profile passed **63/63** at seed 9187. These include a named tool, integer formulas, calendar arithmetic, strict JSON, two retrieval prompts and a chained lookup at 1,024 prompt tokens. No blanks, errors or truncations. This small check alone missed a repeatable extraction error.

The separate `schema-suite` used seeds 9190 and 9191, a 1,024-token ceiling, and six strict schemas/tasks. Each task had its own cache namespace, primed once at seed 9192. **42/42 primes** were exact and excluded. With each timed seed the case and fresh/reuse order reversed. Every one of 84 fresh requests had zero cached tokens and all 84 reuses reported the full 262–322 token prompt cached. Speculation was active on all timed requests.

| Task | Schema valid | Exact fresh | Exact reused |
|---|---:|---:|---:|
| Original station extraction | 28/28 | 14/14 | 7/14 |
| Station with explicit field boundary | 28/28 | 14/14 | 14/14 |
| Dispatch code with similar distractors | 28/28 | 14/14 | 14/14 |
| Nested signed reading and boolean | 28/28 | 14/14 | 14/14 |
| Ordered array with repeats | 28/28 | 14/14 | 14/14 |
| Stock reconciliation | 28/28 | 14/14 | 14/14 |

All seven profiles scored **23/24 exact**. The matrix exited 1: all seven failures were wrong `station` values on the **same reused seed 9191**. The original test remains unchanged. Specifying that only the proper name before “station” belongs in the field, preserving case and excluding the word itself, eliminated the observed misses in the paired variant. This is evidence for making extraction boundaries explicit, **not** seven independent failures, proof of cache corruption or a general accuracy gain. Continue to check exact values separately from the schema.

Across all 84 pairs, median reused-minus-fresh wall time was **−215 ms**, with 76 faster reuses. Median server prefill changed by −213 ms and server decode by −0.5 ms. First streamed content or reasoning arrived 216 ms earlier by median; no separate first-token frames were observed. Completion lengths varied.

### Repeating the signed runs

Use a free loopback port with the managed service stopped. Prepare missing profiles first with `FLARE_PROFILE=NAME scripts/prepare.sh`. Run the [offline verification studies](README.md#fixed-trajectory-and-context-experiments) and `model/scripts/profile.sh NAME NEW_DIRECTORY` separately from these uninstrumented comparisons. The last command returns nonzero for any wrong field even if all JSON is valid.

```sh
export HOST=127.0.0.1 PORT=18991 PARALLEL=1 HF_HUB_OFFLINE=1 PREPARE=0
export PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
forward=control,matched,matched-stream,verify,mlp-pipeline,tree-verify,tree-context,control
reverse=control,tree-context,tree-verify,mlp-pipeline,verify,matched-stream,matched,control
profiles=control,verify,mlp-pipeline,matched,matched-stream,tree-verify,tree-context
matrix() { SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 "$@"; }
mixed() { matrix --profiles "$1" --modes decode --tokens "$2" --seed "$3" --scheduler-detail --reps 1; }
mixed "$forward" 128 9187
mixed "$reverse" 320 16600
mixed "$reverse" 128 16600
mixed "$forward" 320 9187
matrix --profiles "$profiles" --modes quality --sizes 1024 --answer-tokens 1024 --seed 9187 --reps 1
matrix --profiles "$profiles" --modes schema-suite --answer-tokens 1024 --seed 9190 --reps 2
```

## Adaptive tree and streaming results

Four new [signed exports](README.md#adaptive-trees-and-streaming-projections), same checkpoint pair and four-slot export geometry as `control`. One active request, low effort, temperature 1, top-k 64, top-p 0.95, no CPU/disk prefix cache or saved scheduler costs. Each export started with the same 198 tuning records. `tree-adaptive` and `tree-async` kept those records and 28 graphs. `tree-verify` added four records and two graphs; `stream` added one record and kept 28 graphs. The [arithmetic study](#software-replay-of-the-first-position) was separate from these serving experiments.

### Mixed generation

Each length used both starting seeds, 9187 and 16600. Two repetitions per seed, each with two code and two prose prompts. Profiles ran in opposite orders between lengths, bracketed by two `control` runs per group. Across all four matrices, **32 launches, 256 timed requests, 57,344 generated tokens**. One excluded warmup per launch. All timed requests reached the limit with zero cached prompt tokens and no sampling clamps. All speculative rounds used width 16. Sampled SM clocks: 2,086–2,093 MHz, peak 74 °C.

Wall rates divide generated tokens (including reasoning) by timed burst seconds, including prefill. The median and range use whole repetitions; code and prose use their own stream times. Server decode excludes the first token. GPU time and emitted tokens use observed speculative rounds. Each candidate below has 16 requests per length, `control` has 32. Comparisons use these contemporaneous controls, not rates from previous runs.

| Budget | Profile | Wall tok/s | vs control | Median (range) | Code / prose | Server decode tok/s | GPU ms/round | Tokens/round |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | control | 40.13 | — | 39.79 (34.54–49.51) | 50.05 / 33.50 | 41.63 | 90.68 | 3.78 |
| | verify | 40.84 | +1.77% | 40.57 (35.24–50.41) | 51.11 / 34.01 | 42.42 | 88.84 | 3.77 |
| | tree | 39.82 | −0.77% | 38.79 (37.91–44.44) | 46.47 / 34.84 | 41.33 | 89.19 | 3.69 |
| | tree-adaptive | 40.57 | +1.10% | 41.42 (36.58–43.59) | 47.49 / 35.41 | 42.12 | 89.13 | 3.76 |
| | tree-async | 40.45 | +0.80% | 41.14 (36.57–43.66) | 47.31 / 35.33 | 42.05 | 89.12 | 3.75 |
| | tree-verify | 40.89 | +1.88% | 41.68 (36.81–44.14) | 47.74 / 35.76 | 42.49 | 88.19 | 3.75 |
| 320 | control | 32.96 | — | 32.66 (30.56–36.69) | 51.96 / 24.14 | 33.35 | 91.06 | 3.04 |
| | verify | 33.60 | +1.92% | 33.30 (31.23–37.08) | 53.03 / 24.59 | 34.00 | 89.24 | 3.03 |
| | tree | 36.27 | +10.03% | 36.64 (34.05–37.96) | 53.00 / 27.57 | 36.75 | 89.59 | 3.29 |
| | tree-adaptive | 36.14 | +9.63% | 36.33 (32.95–39.61) | 51.57 / 27.81 | 36.61 | 89.70 | 3.28 |
| | tree-async | 36.02 | +9.29% | 36.21 (33.19–39.02) | 51.41 / 27.73 | 36.50 | 89.96 | 3.28 |
| | tree-verify | 36.53 | +10.84% | 36.63 (33.55–39.94) | 52.20 / 28.10 | 37.02 | 88.71 | 3.28 |

- **Longer outputs:** `tree-verify` beat `control` by 6.82% and 14.86% in the two seed groups. It used 1,554 rounds vs 1,680.5 on average for control, with 2.6% less GPU time per round. Prose gained 16.42%; code gained only 0.47%. The increase over the original `tree` was **0.73%**, not 10.84%. The sampler changes the generated trajectory.
- **Shorter outputs:** `tree-verify` went from −3.62% to +7.59% between seeds and won only 7/16 requests vs the mean of the surrounding controls. `verify` won 15/16 at 128 and 16/16 at 320. Only 10/16 short `tree-verify`, 11/16 `verify` and 22/32 `control` requests reached visible content. All three reached visible content on every 320-token request. These are not completed-answer rates.
- **What the combination added:** `tree-verify` and `tree-async` used the same number of rounds at both lengths. Compact verification improved throughput by 1.07% and 1.41%, winning 30/32 paired requests. The most frequent signed `tree-verify` graph in Nsight had 1,706 kernels, including planning, routing, 52 tree attention/merge pairs and 104 compact MLP projections. The extra short graphs did not account for the measured gains.
- **Confidence budgeting:** relative to `tree`, `tree-adaptive` gained 1.88% at 128 and lost 0.36% at 320. In the four-prompt eager study each new tree used 425 leaves and rerouted 30 times in 132 rounds (3.879 tokens/round), versus 457 leaves and 32 reroutes in 131 rounds in the earlier `tree` study. Zero through four leaves occurred in 12, 5, 12, 16 and 87 rounds. Replaying the first reroute per prompt matched logits, hidden/assistant vectors and all 52 layers of committed KV, with no uncommitted changes (10 selected inputs per profile). This checks selected paths without a grammar worker, not distributional equivalence.

### Structured output and behavior

Strict JSON, seeds 9187–9191, 1,024-token ceiling. Each seed ran twice in alternating order, once with a new salt and once in the namespace of a separately graded prime. The prime was excluded. Every fresh request reported zero cached tokens, every reuse reported 262. Times are median wall seconds (range); rates are pooled server decode tok/s. Generation length varied, so compare both latency and rate.

| Profile | Fresh seconds | Reused seconds | Decode fresh / reused | Exact fresh / reused |
|---|---:|---:|---:|---:|
| control | 2.33 (1.03–3.76) | 1.53 (1.10–2.63) | 68.69 / 69.61 | 4/5 · 4/5 |
| tree | 10.21 (3.29–13.86) | 10.44 (8.09–13.33) | 11.53 / 11.50 | 4/5 · 4/5 |
| tree-adaptive | 10.24 (3.29–13.92) | 10.45 (8.64–13.34) | 11.49 / 11.49 | 4/5 · 4/5 |
| tree-async | 1.91 (1.59–2.12) | 1.91 (1.42–4.25) | 70.39 / 64.31 | 5/5 · 4/5 |
| tree-verify | 1.88 (1.52–2.09) | 1.88 (1.43–4.17) | 72.75 / 65.42 | 5/5 · 4/5 |
| verify | 2.30 (1.02–3.74) | 1.54 (1.08–2.59) | 69.50 / 70.30 | 4/5 · 4/5 |
| stream | 2.26 (1.02–3.99) | 1.49 (1.13–2.47) | 66.10 / 68.42 | 5/5 · 4/5 |

**Asynchronous grammar delivery restored speculation** on all 20 timed `tree-async` and `tree-verify` requests. Neither synchronous tree emitted any drafts. The parser evaluates only the primary chain; any constrained row disables rerouting for the round, even if a sibling was already computed. An all-allowed parser mask must still be distinct from no parser. The CUDA graph test covered a delayed mask, index zero, a restrictive mask and a return to unmasked replay.

All 70 measured answers were valid JSON of the requested shape, but **59/70 were exact**. Every miss was the station value. Both async trees missed only the reused case at 9191. Every profile failed at least one exact check, so the schema matrix correctly exited 1. This small probe cannot establish better general accuracy. Separately, six profiles passed **72/72** served checks, including the named tool, arithmetic, JSON and retrieval at 1,024 and 8,192 prompt tokens, with no blanks, truncations or errors.

### Streaming attention weights

`stream` bypasses L1 for packed weights, requests early L2 eviction and moves some reads earlier. BF16 bits matched stock for the two 16-row target shapes, including 16-byte-offset weights, plus the output projection's reciprocal calibration and strided/15-row fallbacks. Four warmups, 21 shuffled graph samples per case. Each cell shows median **stock → stream** µs per projection. The 128 MiB read/write passes were outside the timers. Back-to-back is not necessarily resident: QKV/gate alone exceeds the 24 MiB L2.

| Projection | Back-to-back | After write | After read | Rotating layers |
|---|---:|---:|---:|---:|
| QKV/gate | 126.91 → 129.02 | 193.47 → 192.32 | 153.92 → 153.70 | 133.37 → 134.49 |
| Output | 30.72 → 30.72 | 140.22 → 113.06 | 74.72 → 73.66 | 91.13 → 83.83 |

A write can leave dirty lines and overstate the gain. Rotating actual packed weights over three QKV/gate or six output layers exceeded three L2 capacities without a synthetic flush. It saved **8.01%** on output but cost 0.84% on QKV/gate. All nine layer comparisons matched. Activation inputs were reused.

Nsight confirmed 52 projections of each type **after** the draft walk. On the most frequent graph (18 launches each), the median sum of these 104 target kernels was 12.39 ms on `control`, 12.34 on `w4a16` and 11.95 on `stream`. Five assistant output projections **before** the walk used stock split-K 1 on `stream` instead of split-K 4 on the other two exports. This agrees with the different additional tuning decision. The signed comparison is not a change to just the target loads. Traces are diagnostic, never included in throughput.

The two projection profiles ran only in the first two matrices. At 128/9187, wall rates were **41.65 / 41.83 / 39.02 tok/s** (`control` / `w4a16` / `stream`); GPU round times were 90.74 / 90.53 / 90.76 ms. At 320/16600 rates were **31.86 / 31.90 / 32.92**, with 91.03 / 91.00 / 91.08 ms per round. `stream` used 277 vs 258.5 control rounds at 128, and 841 vs 870 at 320. There was no repeatable whole-round saving.

### Reproducing the comparisons

Prepare the named profiles first. Stop serving and use a dedicated loopback port and fresh receipt directories. Run the schema command separately because an exact-value miss returns nonzero after the matrix completes.

```sh
export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
trial() { SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 "$@"; }
mixed() { trial --modes decode --reps 2 --scheduler-detail --tokens "$1" --seed "$2" --profiles "$3"; }
mixed 128 9187 control,tree,tree-adaptive,tree-async,tree-verify,verify,w4a16,stream,control
mixed 320 16600 control,stream,w4a16,verify,tree-verify,tree-async,tree-adaptive,tree,control
mixed 128 16600 control,verify,tree-verify,tree-async,tree-adaptive,tree,control
mixed 320 9187 control,tree,tree-adaptive,tree-async,tree-verify,verify,control
trial --modes quality --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187 \
  --profiles control,tree-adaptive,tree-async,tree-verify,stream,verify
trial --modes schema --reps 5 --answer-tokens 1024 --seed 9187 \
  --profiles control,tree,tree-adaptive,tree-async,tree-verify,verify,stream
```

For separate diagnostic runs, use `model/scripts/study.sh --profile NAME --tokens 128 --receipt work/NAME-paths.json` for each new tree, `model/scripts/projections.sh --profile stream --receipt work/stream.json` for rotation, and `model/scripts/profile.sh NAME work/NAME-nsys` for `tree-verify`, `stream`, `w4a16` and `control`. Choose unused output paths.

## GB10 tree, projection, fusion and sampling trials

All four opt-in profiles used separate signed 28-graph exports of the same checkpoint pair, BF16 target KV, four export slots and a 2,048-token prefill chunk. Each started from the control's tuning data. The `w4a16` export also measured nine candidates during preparation; the other three reported no new measurements. One active request, no CPU or disk prefix cache, fresh scheduler costs per launch. For preparation and range limits see [GB10 trials](README.md#gb10-verification-and-sampling-trials).

### Kernel and path checks

- **Coupled tree:** `model/scripts/study.sh --profile tree --tokens 128 --receipt work/tree-paths.json` ran four eager prompts. Of 457 alternate leaves across 131 rounds, 32 were selected. Mean output was 3.985 tokens/round. The first selected branch of each prompt was replayed as a linear path through the same decoder. Across 19 committed input positions, logits, hidden and assistant context values matched exactly; all 52 layers had zero committed KV mismatches and zero changes in uncommitted rows. Separate CUDA tests compared both attention modes against a parent-walking PyTorch reference, including ring wrap, ragged batches, page boundaries, sibling isolation and graph replay. This does not prove full-distribution equivalence or parity with Transformers.
- **W4A16:** `model/scripts/projections.sh --profile w4a16 --receipt work/w4a16.json` compared layer-zero checkpoint weights against the signed control tactics: 16 rows, 64 output columns per CTA, four warps, split-K 1 and 4. All BF16 bits matched over zero, small, unit, large and row-impulse inputs, with additional checks for reciprocal scaling and stock dispatch on strided and 15-row inputs. Four warmups, then 21 shuffled CUDA graph timings per case. Median QKV/gate latency improved **152.10 → 135.39 µs warm** but regressed **197.54 → 219.46 µs** after a 128 MiB flush. The output projection took 30.72 → 30.72 µs warm and 138.27 → 137.12 µs flushed. These are isolated kernel medians, not per-token savings.
- **Signed dispatch:** separate `model/scripts/profile.sh PROFILE NEW_DIRECTORY` Nsight traces confirmed the common tree graph ran planning and routing plus 52 split-attention and 52 merge kernels. The W4A16 graph ran 52 specialized QKV/gate and 52 output kernels after the draft walk, **plus five** matching assistant kernels before it. The fused graph ran 39 sliding-window and 13 global KV fusions, cutting the common graph from 1,818 kernels to 1,406. Fused staging, real paged attention, accepted-prefix writes and changed-metadata replay passed the focused CUDA comparisons. Eager checks do not establish bitwise equivalence of the compiled service. No profiled run was used for throughput.

### Signed single-user results

Four serial requests per repetition (two code, two prose), `low` effort, temperature 1, top-k 64 and top-p 0.95 unless noted. The 128- and 320-token matrices reversed profile order. We then swapped the seed blocks between lengths for `tree` and ran separate sampling trials. Across these 22 launches, excluding one warmup each, **212 requests generated 45,568 tokens** with no prefix hits or sampling clamps. All reached the token limit. Sampled SM clocks were 2,086–2,093 MHz; peak 75 °C.

```sh
# Stop serving first. Prepare each signed profile once; see README.
export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
measure() {
  SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 --modes decode --scheduler-detail \
    --tokens "$1" --reps "$2" --seed "$3" --profiles "$4" "${@:5}"
}
measure 128 2 9187 control,tree,w4a16,attn-kv,verify,control
measure 320 3 16600 control,verify,attn-kv,w4a16,tree,control
measure 128 3 16600 control,tree,control
measure 320 2 9187 control,tree,control
measure 128 2 9187 control,sampling,control
measure 128 2 9187 sampling --top-k 20 --top-p 1
```

Pooled tok/s includes prefill and reasoning, dividing total generated tokens by total timed burst seconds. Medians and ranges use whole repetitions. Each `control` row pools the launches before and after that group. Code and prose use their own stream times. Server decode divides tokens after the first by the server's first-to-last token interval. GPU time and emitted tokens use measured speculative rounds, not the number of advertised drafts. All timed speculation was width 16.

| Tokens / first seed | Profile | Pooled tok/s | Median (range) | Code / prose | Server decode tok/s | GPU ms/round | Tokens/round |
|---|---|---:|---:|---:|---:|---:|---:|
| 128 / 9187 | control | 43.06 | 43.04 (40.83–45.76) | 54.58 / 35.57 | 44.91 | 89.92 | 4.04 |
| | tree | 39.97 | 39.99 (39.24–40.73) | 44.30 / 36.42 | 41.50 | 88.98 | 3.69 |
| | w4a16 | 42.68 | 42.77 (40.76–44.79) | 54.30 / 35.16 | 44.47 | 90.61 | 4.03 |
| | attn-kv | 40.63 | 40.81 (38.08–43.54) | 48.07 / 35.18 | 42.26 | 89.33 | 3.78 |
| | verify | 43.48 | 43.57 (41.60–45.55) | 54.82 / 36.03 | 45.31 | 88.95 | 4.03 |
| 320 / 16600 | control | 33.98 | 34.05 (31.55–36.75) | 55.57 / 24.47 | 34.38 | 91.23 | 3.14 |
| | verify | 34.54 | 34.60 (32.25–37.13) | 56.85 / 24.81 | 34.97 | 89.70 | 3.14 |
| | attn-kv | 33.58 | 33.58 (32.20–35.08) | 48.91 / 25.56 | 33.97 | 89.84 | 3.05 |
| | w4a16 | 33.95 | 34.01 (31.54–36.70) | 55.58 / 24.44 | 34.37 | 91.27 | 3.14 |
| | tree | 37.37 | 37.82 (35.30–39.20) | 60.45 / 27.04 | 37.88 | 89.65 | 3.40 |
| 128 / 16600 | control | 39.66 | 41.18 (35.00–43.96) | 48.35 / 33.62 | 41.12 | 90.68 | 3.73 |
| | tree | 42.27 | 43.25 (37.17–47.75) | 47.72 / 37.94 | 43.97 | 89.30 | 3.93 |
| 320 / 9187 | control | 37.17 | 37.35 (34.77–39.86) | 62.37 / 26.48 | 37.67 | 91.03 | 3.43 |
| | tree | 36.93 | 36.93 (36.65–37.21) | 56.37 / 27.46 | 37.44 | 89.66 | 3.36 |

**Tree speed depended on the sample, not just the output budget.** At 128 tokens, changing the starting seed from 9187 to 16600 flipped the change from −7.18% to +6.59%. Restricting both to the first eight requests still gave −7.18% vs +5.63%. At 320 tokens it was −0.65% vs +9.97%. In the winning long group, `tree` needed 1,127 rounds vs 1,220 on average for `control`, with only 1.74% less GPU time per round. In the other long group it needed 760 vs 744. The sampler changes trajectories, so this is not a comparison on identical generated text.

Pooling both seed groups (20 requests per length for `tree`, 40 for the bracketing controls), throughput went from **40.95 to 41.32 tok/s (+0.90%)** at 128 and **35.19 to 37.19 (+5.69%)** at 320. At 320 the combined coding rates were 58.11 vs 58.75 tok/s. At 128 only 13/20 tree requests and 28/40 controls reached visible content; at 320 all did. Do not use these numbers as visible answer rates.

In the two full matrices `verify` beat the mean time of the surrounding controls on 19/20 matched requests (+0.97% and +1.66% pooled). `w4a16` was flat to slower (−0.90%, −0.08%). `attn-kv` reduced launch count and slightly shortened rounds but emitted fewer tokens per round (−5.66%, −1.18% throughput). Neither isolated kernel result warrants switching the serving profile.

**Behavior:** `SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 --modes quality --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187 --profiles tree,w4a16,attn-kv,verify` exited 1. `tree` passed 11/12, missing only the exact `station` value. The other three passed 12/12, as did `control` and `sampling` in the separate policy runs. No errors, blank answers or truncation. The named tool and all retrieval positions passed on every profile.

Repeating the strict JSON case alone with fresh salts at seeds 9187–9191 gave **5/5 on control vs 3/5 on tree**. Both misses returned `Kestrel station` instead of `Kestrel`. The tree export disables asynchronous grammar delivery for branch safety. The server reported zero draft tokens on all five schema calls, vs 165–330 on control. Median request time rose from **1.63 to 9.91 s** and pooled server decode fell from 78.95 to 11.45 tok/s. This is a measured cost of the constrained path, not evidence that an alternate leaf produced the wrong field. Keep `tree` out of structured-output workloads. The separate [independent reference](#independent-nvfp4-packing-and-accumulation) still fails its strict first-position check.

## Single-user verification and assistant results

**`verify` was fastest at both lengths in this earlier comparison.** It combined compact 16-row MLP projections, BF16 SwiGLU packing and live sliding-window staging. Its fixed-width rounds took about 2% less GPU time for essentially the same number of emitted tokens. `dynamic` used the **same signed core** with adaptive verification. `hidden` changed only the assistant's selector projection relative to `control`. Neither beat `verify` overall.

```sh
# With serving stopped and the control, verify and hidden cores prepared:
export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
for profiles in control,verify,dynamic,control control,hidden,control; do
  SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 --profiles "$profiles" --modes decode \
    --tokens 128 --reps 2 --seed 9187 --scheduler-detail
done
SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 --profiles control,hidden,dynamic,verify,control --modes decode \
  --tokens 320 --reps 3 --seed 16600 --scheduler-detail
SCHEDULER_COST_CACHE=0 model/scripts/benchmark-matrix.sh --clients 1 --profiles control,verify,dynamic,hidden --modes quality \
  --sizes 1024,8192 --answer-tokens 1024 --reps 3 --seed 9187
```

The 0.7.8 rows used `control` for each length and the quality run. Only the runtime changed. The exporter and core were from 0.7.7. Both new exports started from the same 198 tuning records. All had four slots at export, one active request, BF16 KV and 2,048-token prefill. There were 28 graphs for `hidden`, 30 for `verify` including the extra 4- and 8-row graphs.

| Tokens | Profile (runtime) | Pooled tok/s | Median (range) | Code / prose | Server decode tok/s | GPU ms/round | Tokens/round |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | control (0.7.7) | 42.38 | 42.43 (40.50–44.49) | 53.70 / 35.01 | 44.12 | 91.34 | 4.03 |
| 128 | verify | 43.25 | 43.34 (41.38–45.30) | 54.78 / 35.73 | 45.01 | 89.53 | 4.03 |
| 128 | dynamic | 42.25 | 42.47 (39.47–45.46) | 53.81 / 34.79 | 43.96 | 89.20 | 3.92 |
| 128 | hidden | 38.49 | 38.63 (36.32–40.93) | 46.41 / 32.88 | 39.93 | 91.15 | 3.64 |
| 128 | control (0.7.8) | 42.39 | 42.48 (40.54–44.42) | 53.72 / 35.01 | 44.07 | 91.43 | 4.03 |
| 320 | control (0.7.7) | 33.74 | 33.80 (31.33–36.51) | 55.34 / 24.27 | 34.15 | 91.98 | 3.14 |
| 320 | verify | 34.45 | 34.53 (31.99–37.25) | 56.35 / 24.81 | 34.88 | 90.02 | 3.14 |
| 320 | dynamic | 34.05 | 34.53 (30.81–37.46) | 53.91 / 24.88 | 34.46 | 89.20 | 3.07 |
| 320 | hidden | 33.61 | 33.70 (32.18–35.08) | 52.89 / 24.63 | 34.02 | 91.62 | 3.12 |
| 320 | control (0.7.8) | 33.71 | 33.89 (31.23–36.42) | 55.19 / 24.27 | 34.12 | 92.16 | 3.15 |

Unless marked, runtime was 0.7.7. Four serial requests per repetition; `low` effort, temperature 1, top-p 0.95, top-k 64. Excluding one warmup per launch, all **136 requests** completed their budgets (31,232 generated tokens) without cached tokens or sampling clamps. Sampled SM clocks were 2,086–2,093 MHz; peak 73 °C. Pooled throughput divides total generated tokens, including reasoning, by total active burst time including prefill. Medians and ranges are across repetitions, pooling all four short and both long 0.7.7 control launches. Server decode excludes the first generated token and prefill. Compare within a length: seeds differ too.

The end-to-end gains were **2.05% and 2.12%**; decode-only gains were 2.02% and 2.13%. `verify` beat the mean time of its two surrounding controls for each of the 20 matched requests. Gains by four-prompt repetition ranged from 1.85% to 2.40%. This is a small but consistent result on these prompts, not a general speed guarantee. [Fresh scheduler costs](#short-prompt-latency-and-scheduler-cost-cache) kept timed prefill between 130 and 158 ms, including five in-process timing refreshes across the matrices.

**Behavioral checks:** both quality matrices completed with exit 1. `control` on both versions, `verify` and `dynamic` each scored **35/36**; `hidden` scored **36/36**. All four misses were the exact `station` value in the schema task at seed 9188. The repeated calendar, schema and named-tool prompts reused GPU prefixes. No blanks, errors, truncations, named-call, retrieval, two-hop or code failures. In a separate run of the schema and named tool with a **fresh salt** for each request (seeds 9187–9191), `dynamic` missed `station` at 9187 and the other four configurations passed 10/10 each. One field does not establish a quality advantage or show that reuse caused a miss. The independent [numerical gate](#centered-normalization-and-the-independent-gate) remains separate and does not certify the signed graphs.

### Where the time went

- **Verification.** In a separate `model/scripts/profile.sh verify` Nsight capture, the common graph (23 launches) ran 104 compact K512 MLP kernels and 39 live-window kernels. Fusion removed the 52 standalone activations, bringing the graph from 1,818 to 1,766 kernels. Median span was 88.85 ms; mean proposal and target regions were 11.71 and 77.09 ms. The MLPs alone still took 53.58 ms, comparable to the earlier 53.49 ms control trace. The trace confirms dispatch, not a 2% improvement in the MLPs alone. Four less frequent launches retained the original dense and activation kernels.
- **Adaptive widths.** In the 320-token run, `dynamic` used widths 1/4/8/16 for 9/146/189/901 rounds. **314 of the 335** width-4/8 rounds were on prose. Mean costs were 86.58 ms at four rows and 88.04 ms at eight, versus 90.02 ms at sixteen. The draft backbone still processes a block. Shorter paths saved little time and committed fewer tokens. These are selected workloads, not identical rows across widths.
- **Proposal confidence.** In the eager baseline, 612 reached positions with top probability ≥0.9 were accepted 91.8% of the time. At 0.3–0.4 it was 27.3% of 55. Cutting every 16-row round to the first four or eight rows of the **same** proposals would have reduced 3.80 emitted tokens/round to 2.50 or 3.24. That would require round costs below 65.7% or 85.2% of the original to break even. This is a prefix estimate, not a simulation of the scheduler.
- **Deeper assistant fit.** The [hidden projection study](README.md#offline-diagnosis-and-profiling) trained 27,648 rank-four parameters on 8,179 reached decisions from 64 synthetic prompts. On 2,058 decisions from 16 disjoint prompts, epoch 2 of 8 increased answer-weighted overlap from 65.473% to 65.540% under the same replay arithmetic. On fresh eager trajectories, tokens/round fell from 3.80 to 3.71 (code 4.93 → 5.01; prose 3.07 → 2.93). The signed short run lost 9.2% throughput. Static overlap alone is not a reason to deploy an adapter.

### Runtime and public prompt comparisons

**Hyperflare 0.7.8** changed single-user pooled rates by less than 0.1% in either direction. To check [#1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113) separately, we allowed two requests and submitted a short, 163-token prompt as soon as a 192-token coding generation streamed its first delta. After an excluded pair, all four followers per version emitted a token before the first request ended. Median time to the first token frame was 321 ms on 0.7.7 and 330 ms on 0.7.8. We saw no starvation with the default balanced policy; this is not the upstream throughput-policy reproducer.

Both versions answered the four [reasoning problems](#reasoning-cost) correctly at `low` with a 2,048-token allowance (84–204 reasoning tokens). With `thinking_token_budget: 16` both returned **HTTP 400** on all four: unsupported reasoning format, zero budget cuts. [#1264](https://github.com/NVIDIA/hyperflare-inference/pull/1264) did not add this capability for our Glimmer core.

**MiaAI-Lab comparison.** We used the [SparkDash hash-map prose prompt](https://github.com/MiaAI-Lab/sparkDash/blob/85076c7a5e5d19b8e02ce6409d073246bc745ffa/src/shared/llmPrompts.js#L53-L56) and [stream timing](https://github.com/MiaAI-Lab/sparkDash/blob/85076c7a5e5d19b8e02ce6409d073246bc745ffa/server/collectors/LlmStreaming.js#L772-L784): completion tokens minus one, divided by seconds from first to last text or reasoning delta. Single client, one excluded 32-token warmup per profile, 400 generated tokens, fresh salts, seeds 9187–9189, alternating effort order. Both signed cores advertised fixed temperature 1, top-p 0.95 and top-k 64. We excluded incompatible top-p 1 / top-k 20 rather than measure a clamped request.

| Profile | Median streamed decode tok/s, low (range) | Median streamed decode tok/s, xhigh (range) |
|---|---:|---:|
| control | 41.04 (37.51–42.74) | 32.69 (30.68–34.29) |
| verify | 41.90 (38.27–43.58) | 33.35 (31.29–35.89) |

All twelve hit the length limit. `low` produced visible content on all six after 29–99 reasoning tokens. `xhigh` spent all 400 tokens on reasoning every time. Do not compare these directly to the [published 52.9 tok/s](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark/tree/85b03b3de0be1b654b8d3e230f13cfd498602576#performance-1-dgx-spark--official-sparkdash): the checkpoint, sampler, engine and context policy differ. No TensorFlow or TensorFold runtime is needed for these tests.

### Adjustable top-k and top-p

On the [mixed 128-token workload](#signed-single-user-results), first seed 9187, the adjustable export cost 0.36% at the default settings. Changing its distribution to k=20, p=1 reduced throughput another 11.66%, mostly through fewer tokens per verification round. Both policies passed 12/12 behavioral checks on this seed. The k=20 launch was separate, not bracketed. No change to the default policy is recommended.

| Profile / k / p | Pooled tok/s | Median (range) | Code / prose | Server decode tok/s | GPU ms/round | Tokens/round |
|---|---:|---:|---:|---:|---:|---:|
| control / 64 / 0.95 | 42.47 | 42.54 (40.67–44.46) | 53.91 / 35.04 | 44.19 | 91.20 | 4.03 |
| sampling / 64 / 0.95 | 42.32 | 42.40 (40.57–44.22) | 53.66 / 34.93 | 44.07 | 91.45 | 4.03 |
| sampling / 20 / 1 | 37.38 | 37.44 (36.00–38.87) | 46.12 / 31.43 | 38.73 | 91.37 | 3.54 |

The separate `sampling` export makes the previously excluded request possible. Temperature stays at 1. The native server advertised top-k 1–64 and top-p 0.01–1. With one client, the earlier SparkDash hash-map prompt and timing method, one excluded warmup, fresh salts, alternating order over seeds 9187–9189, both efforts and four policies, all 24 calls generated 400 tokens with no cache hits or sampling clamps. Two additional 64-token requests at k=1 and p=0.01 or 1 exercised the endpoints without clamping.

| Top-k | Top-p | Median streamed tok/s, low (range) | Median streamed tok/s, xhigh (range) |
|---:|---:|---:|---:|
| 64 | 0.95 | 41.14 (37.80–42.92) | 32.81 (30.82–34.96) |
| 20 | 0.95 | 41.11 (39.40–43.98) | 34.99 (30.51–39.64) |
| 64 | 1 | 39.58 (38.05–40.09) | 33.61 (33.61–36.68) |
| 20 | 1 | 40.05 (36.94–41.96) | 33.12 (28.16–39.60) |

Every `low` call reached visible text after 29–99 reasoning tokens. Every `xhigh` call was reasoning-only at the limit. None of these measurements establishes an answer-quality advantage or reproduces the other engine's checkpoint and decoding strategy. Changing the distribution also changes how well the assistant predicts the next token.

## Short-prompt latency and scheduler cost cache

The roughly 0.9 s outliers in the earlier [matched trials](#matched-single-user-trials) were reproducible **after** warmup. To isolate the cause, we ran the same signed `control` with a 205-token prompt, low effort and one excluded 128-token generation at each launch. One saved-cost run preceded the fresh-cost matrix, another followed it. The launcher readiness check and all timed samples were retained. Prompt cache hits and sampling clamps were zero.

| Saved graph costs | First timed prefill, two launches | Timed refresh events on those first requests | Pooled tok/s | Decode only tok/s |
|---|---:|---:|---:|---:|
| On | 897.8 / 913.7 ms | 1 / 1 | 41.89 | 45.01 |
| Off | 131.5 / 131.3 ms | 0 / 0 | 42.39 | 44.16 |

With saved costs, the excluded warmups took 132 ms of prefill. The first timed request's `timing_refresh` counter then increased by **897.774 and 913.716 ms**, within 3 µs of the respective server prefill times. It was not a cold checkpoint read or extra reasoning. The [Helios refresh policy](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.7/docs/scheduling-runtime-design.md#funded-timing-refresh) lets a stale alternative displace a normal winner. In a separate earlier 32-token Nsight control capture, the outlier was on request four, not request one: a 926 ms, 2,250-kernel prefill graph instead of the usual 131–140 ms, 1,977-kernel graph. Its SiLU grid was 8× larger. That trace establishes different graph work, not the identity of the graph in the timed runs.

For repeatable short sessions use `PARALLEL=1 PREPARE=0 SCHEDULER_COST_CACHE=0 FLARE_PROFILE=control ./start.sh` with the service stopped. It leaves saved costs intact but requires new discovery. This fixed **that outlier** on this workload, not steady-state decode; even the accepted lengths varied with scheduling. Do not discard slow samples or assume the same tradeoff for long contexts or concurrent clients.

## Matched single-user trials

**Keep `control`.** `tuned-window` was fastest at both lengths, but the gain after prefill was less than 1%. `projection` was close behind. The larger `distilled` assistant update reduced throughput. All three remain opt-in.

Unlike the [one-slot trials](#single-user-kernel-and-assistant-trials), these signed exports kept the original four slots, 2,048-token prefill chunk, 15 drafts, fixed 16-row verification, BF16 KV and autotuning policy. Each built 28 graphs using a private snapshot of the same 198 control tuning records. The export logs showed no new tactic races. The control manifest matched the earlier trial; each profile's manifest matched across both lengths and quality testing.

```sh
# Prepare the three profiles as in README, then run with serving stopped.
(
  export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
  model/scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes decode --tokens 128 --seed 9187 \
    --profiles control,tuned-window,projection,distilled,control
  model/scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes decode --tokens 320 --seed 16600 \
    --profiles control,distilled,projection,tuned-window,control
  model/scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes quality --sizes 1024,8192 \
    --answer-tokens 1024 --seed 9187 --profiles control,tuned-window,projection,distilled
)
```

One excluded warmup per launch, then four serial code/prose requests per repetition at `low` effort, temperature 1.0, top-p 0.95 and top-k 64. All 120 timed requests were cold, unclamped and reached the requested budget (26,880 generated tokens). Sampled SM clocks were 2,086–2,093 MHz; peak temperature was 73 °C. Compare profiles **within** each budget: seeds also changed between lengths.

| Budget | Profile | Pooled tok/s | Median (range) | Code / prose | Decode only tok/s | GPU ms/round | Tokens/round |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | control | 41.62 | 40.87 (39.41–45.12) | 49.55 / 35.88 | 44.23 | 90.15 | 3.99 |
| 128 | tuned-window | 42.67 | 42.07 (40.85–45.33) | 52.19 / 36.09 | 44.46 | 89.93 | 4.00 |
| 128 | projection | 42.53 | 42.04 (40.78–45.00) | 52.03 / 35.97 | 44.30 | 90.01 | 3.99 |
| 128 | distilled | 38.85 | 38.20 (35.61–43.54) | 45.24 / 34.04 | 40.32 | 90.83 | 3.66 |
| 320 | control | 33.60 | 33.85 (30.57–36.93) | 54.03 / 24.38 | 34.23 | 91.26 | 3.12 |
| 320 | tuned-window | 34.13 | 34.25 (31.51–37.10) | 55.74 / 24.60 | 34.54 | 90.59 | 3.13 |
| 320 | projection | 34.11 | 34.23 (31.38–37.21) | 55.79 / 24.56 | 34.53 | 90.63 | 3.13 |
| 320 | distilled | 32.03 | 31.91 (31.01–33.26) | 50.55 / 23.45 | 32.39 | 91.65 | 2.97 |

Pooled rates include prefill and reasoning. The median and range are over three repetitions, six for the two control launches combined. Decode only divides post-prefill tokens by summed server decode time. The two control launches gave 41.71 and 41.53 tok/s at 128, then 33.38 and 33.83 at 320.

**Why the apparent gain is small:** even after warmup, the first timed prefill on each control launch took 0.880–0.905 s versus 0.133–0.148 s on the three new exports. No samples were dropped. Prefill accounted for 80% of `tuned-window`'s saved wall time and 93% of `projection`'s at 128 tokens, and about 44% for both at 320. This is not evidence of a faster verification kernel. Decode-only gains were 0.51% and 0.91% for `tuned-window`, 0.16% and 0.87% for `projection`.

**Quality:** the three-seed matrix completed but returned **exit 1**. `control`, `tuned-window` and `projection` each passed 35/36, missing only the exact JSON `station` value at seed 9188. `distilled` passed 36/36. All retrieval positions, chain sums, named calls and code checks passed; no blank, truncated or errored requests. The repeated calendar, schema and tool prompts reused resident KV on all profiles despite host and disk retention being off.

A separate check used just the same schema task, seeds 9187–9191 and a fresh cache salt per request. All 20 reported zero cached tokens. The control and both kernel profiles scored 5/5 each; `distilled` scored 3/5, missing `station` at 9188 and 9189. These results do not establish that caching caused the misses or that the adapted assistant improved quality.

### Kernel and assistant measurements

- **Compact K512 projections:** `model/scripts/projections.sh` tested both 16-row layer-zero MLP shapes at input scales 1/32, 1 and 4. All four occupancy choices matched the control's BF16 output bits. In the confirmation run (four warmups, 21 shuffled, L2-flushed samples per tactic), the selected occupancy of one took 728.74 vs 731.23 µs for gate/up and 401.38 vs 408.51 µs for down. These are kernel medians, not generation rates.
- **Signed graph dispatch:** `model/scripts/profile.sh` on `control`, `projection` and `tuned-window` captured 23 launches of each most frequent speculative graph, 1,818 kernels per launch. Median spans were 89.06, 88.78 and 88.62 ms respectively. All 104 dense MLP calls used compact K512 on the common `projection` graph (53.00 ms mean sum vs 53.49 ms for control); the two less frequent graphs retained the original kernels. `tuned-window` ran 39 live-window kernels per replay. Node tracing includes warmup and is separate from throughput testing.
- **DFlash2:** the [distillation commands](README.md#offline-diagnosis-and-profiling) fit 4,096 rank-eight successor-table parameters on 8,179 reached positions from 64 synthetic prompts. Another 16 prompts (2,058 positions) selected epoch 1 of 12. Even this best epoch missed the original answer-weighted overlap, 65.40% vs 65.47%. In fresh eager rounds on the four benchmark prompts twice, tokens/round fell from 3.80 to 3.39. The signed runs also needed more rounds. This was a targeted assistant update, not a retrain of the 30B model.

## Single-user kernel and assistant trials

**Keep `control`.** The two control runs pooled to 42.60 tok/s. The best new export, `window`, delivered 39.71 tok/s. It was only 0.5% above the pooled one-slot baseline (39.49 tok/s), well inside the repetition ranges. No candidate earned a default change.

```sh
# With serving stopped, prepare the seven separate trials once.
for p in solo swiglu window norm-rope fused calibrated selector; do
  PARALLEL=1 FLARE_PROFILE="$p" scripts/prepare.sh || break
done
profiles=control,solo,swiglu,window,norm-rope,fused,calibrated,selector
PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 model/scripts/benchmark-matrix.sh \
  --profiles "$profiles,solo,control" --clients 1 --modes decode --reps 3 --tokens 128 --seed 9187
PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 model/scripts/benchmark-matrix.sh \
  --profiles "$profiles" --clients 1 --modes quality --reps 1 --sizes 1024,8192 --answer-tokens 1024 --seed 9187
```

One GB10, one active request, 15 drafts, BF16 KV, no additional prefix retention, `low` effort, temperature 1.0, top-p 0.95 and top-k 64. `control` is the original tuned four-slot export with the runtime limited to one. `solo` is the matched comparison for the new kernels and assistant: one signed slot, a 256-token prefill chunk instead of 2,048, two packed speculative sizes and autotuning off. Differences between these baselines cannot be attributed to slot count alone.

Each timed row covers three repetitions of four serial code/prose requests after an excluded warmup. Pooled speed includes prefill and reasoning. The range and median are across repetitions. The last two columns are per-replay averages from server counters, excluding the first token sampled at prefill.

| Profile | Pooled tok/s | Median (range) | Code | Prose | GPU ms/round | Tokens/round |
|---|---:|---:|---:|---:|---:|---:|
| control | 42.81 | 41.79 (41.29–45.61) | 52.73 | 36.04 | 88.87 | 3.96 |
| solo | 39.42 | 39.99 (36.70–41.92) | 47.00 | 33.94 | 92.56 | 3.79 |
| swiglu | 39.57 | 40.07 (37.00–41.96) | 47.34 | 33.99 | 92.44 | 3.79 |
| window | 39.71 | 40.30 (37.12–42.03) | 47.38 | 34.18 | 91.84 | 3.79 |
| norm-rope | 38.65 | 38.99 (36.44–40.78) | 47.16 | 32.75 | 91.09 | 3.65 |
| fused | 38.80 | 39.38 (36.18–41.17) | 47.64 | 32.72 | 90.21 | 3.62 |
| calibrated | 37.47 | 36.92 (36.27–39.35) | 44.68 | 32.26 | 92.74 | 3.60 |
| selector | 38.19 | 39.54 (35.55–39.79) | 44.09 | 33.69 | 92.90 | 3.68 |
| solo (repeat) | 39.57 | 39.93 (36.84–42.34) | 47.49 | 33.92 | 92.70 | 3.81 |
| control (repeat) | 42.39 | 41.85 (40.62–44.93) | 51.95 | 35.80 | 90.37 | 3.99 |

All 120 timed requests reached 128 tokens without cache hits or sampling clamps. Peak sampled GPU temperature was 70 °C. Both baseline manifest hashes matched their repeats, and the eight distinct manifests matched the corresponding quality runs. The signed `fused` graph spent 2.5% less GPU time per round than the first `solo`, but required **421 vs 402 rounds** for the same 1,524 post-prefill tokens. Faster rounds did not mean faster answers.

**Behavior:** seven profiles passed all 12 tasks. `calibrated` passed 11/12: correct JSON fields, count and boolean, wrong exact `station` value. The paired check against the previous matching native receipt flagged this one regression. No blanks, truncations, request errors or retrieval failures in the 96 cases. One seed is not a general accuracy estimate. See [first-position isolation](#first-position-isolation) for the separate numerical failure.

### Draft prediction and rejection depth

```sh
model/scripts/study.sh --profile solo --fit work/adapter.json --receipt work/solo-study.json --tokens 128 --reps 2
for p in calibrated selector; do
  model/scripts/study.sh --profile "$p" --receipt "work/$p-study.json" --tokens 128 --reps 2
done
```

Eight separate synthetic training prompts gave 1,019 reached proposal positions over 354 rounds. The target supervised a bounded 256-channel update to the assistant successor codebook; a fresh fit reproduced the saved gains and temperature exactly. Training overlap was 66.68% unmodified, 66.74% with the best of nine proposal temperatures (0.85), and 67.40% with the channel update alone. These are fits on the training shortlist, not served results or a full assistant retrain.

The held-out study used the four benchmark prompts twice, uncompiled, and stopped only at a complete round after at least 128 tokens. Mass denotes filtered target probability covered by the 16 nominees; overlap is the sum of `min(p, q)` aligned by token ID. Both are averaged over **reached** positions, including the first rejection but not its speculative suffix. Different sampled paths can give different mixes of reasoning and answers.

| Proposal | Rounds | First rejection at 1 or 2 | All 15 accepted | Target mass | Overlap | Tokens/round |
|---|---:|---:|---:|---:|---:|---:|
| solo | 276 | 151 | 8 | 91.28% | 73.56% | 3.80 |
| calibrated | 257 | 124 | 10 | 92.47% | 75.60% | 4.02 |
| selector | 269 | 144 | 7 | 91.01% | 74.12% | 3.85 |

For `solo`, 80 rounds rejected the first proposal and 71 rejected the second. Conditional acceptance was 479/588 (81.5%) during reasoning and 251/408 (61.5%) in the answer phase; header decisions are separate. Code emitted 4.93 tokens/round versus 3.07 for prose. The modest gains in the eager study **did not transfer** to the fixed-budget signed benchmark. Calibration in particular saw more reasoning decisions in the eager study (730 vs 588). Neither the study nor the served comparisons establish a general advantage for changing the assistant.

### CUDA graph measurements

```sh
for p in control solo fused; do model/scripts/profile.sh "$p" "work/trace-$p"; done
```

Nsight Systems 2025.3.2, CUDA node tracing, one warmup plus four 32-token serial requests, seed 9187. The most frequent speculative graph for each profile is shown; capture includes startup and warmup. These are **instrumented** timings, not throughput measurements. The proposal region ends with the selector walk; the target region ends at the start of target top-k. Kernel-category durations can overlap and should not be added to these regions.

| Profile | Launches | Kernels/launch | Median span (ms) | Mean proposal / target (ms) | Mean dense GEMM / non-head NVFP4 multi-row / vocabulary (ms) |
|---|---:|---:|---:|---:|---:|
| control | 23 | 1,818 | 90.76 | 11.72 / 79.17 | 54.79 / 19.93 / 7.24 |
| solo | 17 | 1,820 | 92.34 | 12.53 / 80.90 | 56.81 / 20.46 / 8.58 |
| fused | 31 | 1,309 | 88.87 | 11.86 / 76.78 | 55.75 / 19.70 / 8.21 |

On the control, mean verification-to-commit was 0.14 ms, the tail 1.20 ms and gaps without a kernel 1.68 ms across the entire 92.22 ms mean span. Projections dominate. `fused` removed 28% of the kernel launches relative to `solo`. Each common replay showed **39 live-window, 52 Q/K normalization and 104 post-norm residual kernels**, and the 52 separate activation kernels disappeared. The vocabulary heads used 3,157 blocks each on the tuned control versus 6,314 on the heuristic one-slot graphs.

## Verification capacity

```sh
model/scripts/benchmark-matrix.sh --profiles control,fixed32,balanced,adaptive,fixed64,wide,batch8,control \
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
model/scripts/benchmark-matrix.sh --profiles control,fixed64,batch8 --modes decode \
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
  model/scripts/benchmark-matrix.sh --profiles "$profile" --modes prefill \
    --sizes 8192,32768,131072 --answer-tokens 32 --reps 2 --seed 9187
  model/scripts/benchmark-matrix.sh --profiles "$profile" --modes quality \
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
  model/scripts/benchmark-matrix.sh --profiles control --modes cache --cache-clients 4 \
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
  model/scripts/benchmark-matrix.sh --profiles fixed64 --modes decode,cache,quality \
    --clients 4 --cache-clients 4 --sizes 8192 --reps 1 --tokens 128 --answer-tokens 1024 --seed 9187
```

The combined smoke test passed decode and cache checks. The changed question reused 8,170 tokens (0.142 s vs 4.253 s cold) and DRAM restored the victim after pressure. **Quality was 8/9**: the strict JSON object had the correct keys, count and boolean but missed the exact station name. Do not assume the separate optimizations preserve all task scores when combined.

A separate schema-only check ran seeds 9187–9191, one fresh salt per request, on both `control` and `fixed64` with default settings and with the small-pool/DRAM settings above. Default runs and `control` with DRAM met the exact check 5/5 each. `fixed64` with DRAM scored 4/5: one reply added “station” to the expected `Kestrel`. All 20 prompts were cold and all other fields passed. The seed of that miss differed from the combined smoke test; neither cache reuse nor a particular kernel is established as its cause.

## Reasoning cost

```sh
model/scripts/benchmark-matrix.sh --profiles control --modes reasoning --reps 1 --seed 9187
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
model/scripts/benchmark-matrix.sh --profiles native,control,fixed64,batch8 --modes quality \
  --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187 --output work/behavior
model/scripts/qualify.sh --compare work/behavior/01-native-quality.json work/behavior/03-fixed64-quality.json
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

The [pinned Spark image](https://github.com/AdrianBinDC/Muse-Glimmer-1.5-30B-NVFP4-SGLang-DGX-Spark) loaded all five verified target shards and the matching DFlash2 assistant. `model/scripts/sglang.sh --profile c8 --wait-timeout 900` used eight slots, an eight-token speculative block, BF16 KV, FlashInfer attention, Marlin FP4, a 524,288-token context setting and 0.70 static memory fraction. The service reported that fused KV materialization was unavailable for its quantized projection and fused selection required SM100. Startup and kernel tuning are excluded.

```sh
# Run against the dedicated SGLang server. Use a fresh private receipt path per run.
model/scripts/benchmark.sh --backend sglang --mode decode --clients 4 --lanes 4 \
  --reps 3 --tokens 128 --seed 9187 --receipt work/sglang-four.json
model/scripts/qualify.sh --backend sglang --sizes 1024,8192 --tokens 1024 \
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
  model/scripts/benchmark-matrix.sh --profiles "$profile" --modes decode --clients 1,4 \
    --reps 3 --tokens 128 --seed 9187
  if test "$profile" != control; then
    model/scripts/benchmark-matrix.sh --profiles "$profile" --modes quality \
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
model/scripts/qualify.sh --numerical --receipt work/numerical.json
```

**The strict numerical gate failed (exit 1).** The verified checkpoint ran end to end with all logits finite. In the five-token incremental probe, the first position after a one-token prefill produced top-1 ID 2084 versus reference 2182 (cosine 0.980453; minimum required 0.99). Top-two margins were 0.25 and 0.8125 respectively. Positions 2–5 matched top-1 with cosine ≥0.993688. At position 5, single prefill and incremental decode agreed on ID 13796.

The long gate passed. Chunked prefill versus reference had cosine 0.998880 at position 2,048 and 0.997706 at 4,096. Single-chunk versus two-chunk prefill at 4,096 had cosine 0.999992. All three comparisons agreed on top-1.

The reference uses Transformers eager attention and checkpoint-prescribed NVFP4 projection arithmetic. The candidate uses target-only TP1 uncompiled forwards with BF16 KV. Neither DFlash2 nor a compiled experimental core was involved. The [upstream recipe](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) also reports open numerical parity. Correct answers on a behavioral suite cannot substitute for numerical parity.

### First-position isolation

```sh
model/scripts/qualify.sh --numerical --numerical-mode trace --receipt work/trace-rows.json
model/scripts/qualify.sh --numerical --numerical-mode long --receipt work/control-long.json
for p in swiglu norm-rope fused; do
  model/scripts/qualify.sh --numerical --numerical-profile "$p" --receipt "work/$p-numerical.json"
done
```

**Only input position 1 failed** in each set of strict checks. The original gate remains finite logits, cosine ≥0.99 **and** matching top-1. The table compares target-only uncompiled paths, not the compiled speculative graphs. The window kernel only runs during speculative verification, so it cannot be qualified by this probe.

| Target | Position 1 top-1 / reference | Cosine | Minimum cosine, positions 2–5 | Minimum long cosine |
|---|---:|---:|---:|---:|
| control and swiglu | 2084 / 2182 | 0.980453 | 0.993689 | 0.997706 |
| norm-rope and fused | 198 / 2182 | 0.975779 | 0.991570 | 0.998210 |

The trace compared 1,147 first-row vectors per path pair: embeddings, 22 stages in each of 52 layers and the final normalization. All were finite. In **all six paths**, attention received the projected V and returned its exact grouped-head expansion at every layer (624 checks). The one- and five-token Hyperflare prefills, both padded to 128 rows, matched at all taps and on the first logits. The five-token forward normally samples its last row; for this comparison the actual first hidden row was passed through its prepared norm and head.

- Against the five-token reference, embeddings and the initial norms matched. The first different tap was layer 0 Q (one element, absolute error 0.0000305). Q cannot change single-key attention here. Five gate-projection values also differed, and the gated output then differed. The first component below 0.99 was the layer 23 MLP up projection (zero-based). The component threshold is a diagnostic landmark only.
- Even within the pinned reference, changing the row count from five to one changed the first logits (cosine 0.977942, same top-1). The first differing tap was one layer 0 attention output-projection value. The forced one-token Hyperflare decode chose 2182, but its cosine against the one-token reference was only 0.983204; it is not a passing workaround.
- On identical one-token activations, the two reference NVFP4 scaling calculations differed in 50 of 156 MLP projections. The alternate `flashinfer` reference changed top-1 to 1890 and reached only 0.985834 against Hyperflare prefill. This tests arithmetic, not bitwise equivalence to hardware. The first attention-projection differences precede those MLP scales.

The evidence shows shape and arithmetic sensitivity, not a single proven fault in activation scaling or KV reads. Replacing the reference, special-casing token one or weakening the gate would hide rather than resolve the disagreement.

### Independent NVFP4 packing and accumulation

Run `model/scripts/precision.sh --receipt work/precision.json` with the server stopped and a fresh output path. This first-position diagnostic reads the actual layer inputs and packed activation scratch from the uncompiled TP1 BF16-KV target. It decodes checkpoint weights independently, using explicit E2M1 and E4M3FN tables, FP64 dot products, and nearest-even rounding. It does **not** change the serving kernels or the qualification reference. Three warm uninstrumented observations and the instrumented one produced identical logits.

- **Activation packing:** across 104 MLP inputs the software model that rounds intermediate operations to FP32 matched **all 1,384,448 E2M1 values and 86,528 scale bytes**. Choosing nearest-even at exact physical thresholds instead changed 1,155 values and 105 scales. Higher precision is not the same as reproducing GPU arithmetic.
- **Accumulation:** holding the actual pack and FP32 output scale fixed, a single rounding from FP64 to BF16 differed at 16 output values across the 156 MLP projections. Rounding the FP64 sum to FP32, multiplying by the scale in FP32, then casting to BF16 matched every value. That result does not uniquely identify the hardware accumulation order. For the 261 W4A16 projections (including the vocabulary head), the same FP32 epilogue still left **951 differing BF16 values at 201 sites**, starting in layer 0. The first attention differences occur before activation packing in the MLP.
- **Full trajectory:** the separate one-row Transformers replay with exact-threshold software packing, FP64 dots and single BF16 rounding selected token **1890** versus native **2084**, cosine **0.981584**. It shares non-projection operations with Transformers. The unchanged strict five-row comparison still selected **2182** versus **2084**, cosine **0.980453**. Both miss the 0.99 and top-1 requirements. The staged packing result above is a same-input comparison, not a new passing trajectory.

One GB10 run took 102.4 s for the paired checkpoint reads and comparisons, 96.2 s for the independent reference and 96.4/99.1 s for the pinned five-/one-row references, including weight I/O. The warmed native observation took a median 157.6 ms (155.3–159.0 ms), including request reset and transfer. These are diagnostic costs, **not** decode rates or a kernel speed comparison.

### Software replay of the first position

The extended `model/scripts/precision.sh` study tested four W4A16 accumulation models against the same BF16 inputs. It used checkpoint data and the prepared geometry, not the b12x projection kernels. The best fit was a [published H100/B200-style arithmetic hypothesis](https://arxiv.org/abs/2512.07004v2): group 16 products, align unnormalized products and the previous accumulator to a common exponent with 25 fractional bits, truncate toward zero, and truncate the sum to FP32. Dense and vocabulary projections use different K orders and reductions.

| W4A16 model | BF16 mismatches | Previously wrong values fixed | New mismatches |
|---|---:|---:|---:|
| Previous FP64 dot, FP32 epilogue | 951 | — | — |
| FP64 within each warp partition | 953 | 0 | 2 |
| K16 nearest-even | 952 | 45 | 46 |
| K16 truncate toward zero | 84 | 934 | 67 |
| K16 with 25-bit alignment and truncation | **0** | **951** | **0** |

The last model matched all **1,000,768** output values across 261 sites: 697 former differences in QKV/gate, 227 in output projections and 27 in the vocabulary head. Independently packing W4A4, deriving its gain from checkpoint scales and staging the FP32 epilogue also matched **2,422,784** values across 156 MLP sites. This is a fit on this input and launch geometry, not a general GB10 arithmetic specification. In a separate 128×128 BF16 `torch.mm` probe the same model reproduced all FP32 results at K=16 but not at K=32 or 128.

The one-token replays then read the checkpoint again, without feeding native activations, projection outputs or KV into Transformers. Each step adds one arithmetic change. The baseline below is uncompiled native prefill (top-1 2084).

| Diagnostic trajectory | Top-1 | Cosine vs native | Max absolute logit error |
|---|---:|---:|---:|
| Exact thresholds, FP64 dots | 1890 | 0.981584 | 5.0391 |
| Add W4A16 geometry and 25-bit alignment | 198 | 0.983804 | 5.1250 |
| Add staged W4A4 arithmetic | 198 | 0.981356 | 5.0469 |
| Also run centered norms on 128 rows, selecting row zero | 2084 | 1.000000 | 0 |

The last replay matched **every first-position logit**. The FP64 vector report counts zero different values; the ordinary FP32 cosine calculation returns 0.999980 even for this equal pair. No extra causal tokens were introduced. The three geometry-aware forwards took 100.2, 99.5 and 96.7 seconds including weight reads; these are offline diagnostics, not serving paths.

**The strict qualification still fails.** Native prefill vs the unchanged five-row reference was 2084 vs 2182, cosine 0.980453, below 0.99. Reproducing the native computation on one input explains how the discrepancy can arise. It does not establish which arithmetic is more accurate or qualify the compiled speculative graphs.

### Independent multi-position replay

`model/scripts/precision.sh --positions --receipt work/positions.json` repeated the uncompiled target prefill with 128 prepared rows, then ran two separate Transformers passes per prompt: the original pinned NVFP4 reference and a software replay using the measured W4A16 geometry, 25-bit accumulation hypothesis, staged W4A4 arithmetic and padded norms. Neither reference consumed native activations or KV. The earlier native logits were **reprojected** from their real prefill hidden rows with the prepared one-row head. Only the last position is directly emitted. For each probe all three warmed terminal observations, the instrumented terminal and its reprojection agreed exactly.

| Compared to native prefill | Prompt length | Exact logit vectors | Same top-1 | Same top-1 and cosine ≥ 0.99 | Min cosine |
|---|---:|---:|---:|---:|---:|
| Pinned reference | 5 | 0/5 | 4/5 | 4/5 | 0.980453 |
| Software replay | 5 | 1/5 | 5/5 | 4/5 | 0.989704 |
| Pinned reference | 8 | 0/8 | 8/8 | 6/8 | 0.976045 |
| Software replay | 8 | 1/8 | 6/8 | 6/8 | 0.990352 |

The software replay matched **all 1,147 components and every logit at the first position of both prompts**. At all 11 later positions, the first unequal component was the **layer-zero attention output**. The incoming Q, K and V still matched. The first differences had maximum absolute errors of 0.0625–0.1875, with cosine at least 0.999889. This localizes the first discrepancy; it does not identify the exact arithmetic operation. On the eight-token train prompt the replay's top-1 differed at positions 4 and 7, both with tied leading replay logits. The original reference and native top-1 agreed there.

The unchanged reference still misses the original first-position test (2182 vs 2084) and falls below 0.99 on the first two train positions. The table uses the existing FP32 gate cosine; exactness uses elementwise differences. This is a diagnostic, not an update to the strict prefill/decode qualification. The diagnostic took 421.9 seconds including checkpoint reads and transfers, excluding snapshot verification. Neither reference is a serving benchmark.

### Multi-token attention arithmetic

`model/scripts/precision.sh --attention-replay --receipt work/attention.json` repeats the [independent checkpoint replay](#independent-multi-position-replay) on 5, 8 and 4 tokens (17 positions). The checkpoint replays use the same projection geometry and padded norms. The uninstrumented native last logits repeated exactly; earlier positions use real prefill hidden rows reprojected with the prepared head. No observed activations are injected into the checkpoint-only paths. All logit comparisons were finite. The timings below are **not** service measurements.

| Checkpoint replay vs native prefill | Layer-0 attention values different | Full logits exact | Top-1 matches | Top-1 and cosine ≥0.99 | Minimum cosine |
|---|---:|---:|---:|---:|---:|
| Eager attention | 36,170 | 3/17 | 15/17 | 14/17 | 0.989704 |
| Native-style softmax at layer zero | 1 | 3/17 | 17/17 | 16/17 | 0.988251 |
| Same softmax at every layer | 1 | 3/17 | 16/17 | 15/17 | 0.984220 |
| Same order plus K16 QK and PV at every layer | 0 | 8/17 | 16/17 | 16/17 | 0.995294 |

Layer-zero Q, K and V were already exact. Subtracting the raw score maximum, using base-2 exponents, rounding **unnormalized** weights to BF16 for PV and multiplying by the reciprocal of the pre-rounding FP32 sum removed all but one discrepancy. On separately captured layer-zero inputs, adding the [K16 accumulation model](#software-replay-of-the-first-position) to QK alone removed that last difference; adding it to PV preserved the match. Rounding after normalization instead left 17,024 differences. This distinguishes the arithmetic on these short inputs, not the exact hardware implementation.

The all-layer K16 replay matched **all 374 layer-zero component vectors** and 8 complete 1,147-vector traces. The other nine first diverged in attention, as early as layer 5 (zero-based) on the four-token probe. At position 7 of the eight-token probe the replay picked 26 with a tied maximum vs native 310 despite cosine 0.997094. Software K16 took 1.49–1.52 ms per layer-zero calibration vs 0.084–0.086 ms eager (range of three probe medians, three device samples each). The diagnostic took 1,211 s including checkpoint reads. It is not an inference optimization.

**The unchanged pinned reference still disagrees.** Native vs pinned met the pairwise criteria on 13/17 positions. The original first position was still 2084 vs 2182 with cosine 0.980453. These single-fragment prefill probes do not qualify decode, long context or the signed service.

### SM121 projection replay

The original `trace` study added two one-token Transformers forwards. They read the checkpoint afresh and use the same b12x projection kernels as the uncompiled target, **not** its tensors, KV cache or outputs. Plan metadata matched all 209 launches: four grouped projections per layer over 128 rows and one single-row vocabulary head. Summing per-instance CUDA-event medians (one warmup, three samples) gave 88.31 ms, including 60.59 ms in the MLPs. This excludes setup and non-projection work; it is not token latency.

On identical inputs, 258 of 417 BF16 projection outputs differed from the pinned arithmetic, though all cosines exceeded 0.99979. Across 104 packed MLP inputs, the largest absolute dequantization difference was 1.5625 against the pinned `micro` calculation and 0.00000382 against `flashinfer` math. Agreement at a single operation does not guarantee agreement after 52 layers.

With native projections and **one-row** centered RMSNorms, the diagnostic chose token 198 versus prefill's 2084 (cosine 0.981356). The first difference was one layer-0 post-MLP normalization value (0.0078125); the first different layer output was at layer 10. Running only the four centered norms per layer on **128 rows** instead reproduced every one of 1,147 first-row vectors and all final logits exactly (maximum absolute error zero). This isolates a reduction-shape effect **with native projections held fixed** on this input.

The diagnostic shares kernel implementations, so it cannot certify numerical correctness independently. The unchanged strict comparison still failed only at position 1: 2084 vs 2182, cosine 0.980453. Neither the reference nor the serving default was replaced.

### Centered normalization and the independent gate

The extended `trace` compares all 208 centered norms (four per layer) on **identical inputs**, plus a third native-projection trajectory with a fixed pairwise FP32 reduction tree. The measured single-row replay matched all native outputs. Squaring the BF16 activations in FP32 introduced no difference from the FP64 squares here. Native reduction changed **100 of 208 means** between one and 128 rows; 54 inverse RMS values changed. Seven BF16 outputs at six sites differed (maximum 0.0078125). Substituting **only the padded mean** in the one-row arithmetic reproduced every padded output. This isolates the reduction, not later scaling or casting, as the source of the shape dependence in this test. See also [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations).

| Centered norm | Means changed by padding | BF16 elements changed by padding | BF16 differences from rounded FP64, single / padded |
|---|---:|---:|---:|
| Native mean | 100 | 7 | 14 / 11 |
| Sum × reciprocal | 100 | 7 | 14 / 11 |
| Fixed FP32 tree | 0 | 0 | 15 / 15 |

Stable reduction removed the observed shape sensitivity but was **not** more accurate against rounded FP64. `model/scripts/qualify.sh --numerical --numerical-profile stable` ran on the uncompiled target. All top-1 predictions matched the unchanged independent reference, including **2182** at position one. The first cosine fell from 0.980453 to **0.975051** (maximum absolute logit error 5.203125); this still fails the 0.99 gate. The remaining short comparisons passed (minimum 0.990557), as did the long 2,048/4,096-token checks (minimum 0.996975). Both the original `trace` and `stable` commands exited 1. Stable arithmetic is diagnostic only, not used by any signed profile.

## Applicability of upstream changes

- [Recipes #554](https://github.com/local-inference-lab/hyperflare-recipes/pull/554) uses EXL3 trellis weights for its SM121 wide projections and vocabulary head. Those kernels cannot consume this ModelOpt NVFP4 checkpoint as-is. The matching NVFP4 assistant, 15-draft baseline and top-64 sampling are already in use. Fused Q/K normalization and rotary position encoding are relevant operations, but the [pinned attention code](https://github.com/raphaelamorim/hyperflare-recipes/blob/971c64bc9a9156ecff6aa380c1b6b9014285cf42/hyperflare_recipes/recipes/muse_glimmer/attention.py) combines rotary sliding-window layers and position-free global layers. This study does not claim the EXL3 kernel results.
- [Hyperflare 0.7.8](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.8) includes [#1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113) for a new short request arriving **behind** a decoder, [#1264](https://github.com/NVIDIA/hyperflare-inference/pull/1264) for model-opened reasoning delimiters and [#1291](https://github.com/NVIDIA/hyperflare-inference/pull/1291) for doubled bare-tool names in ATEM. The last one is relevant to Glimmer. These changes do not establish hard reasoning budgets or strict ATEM argument enforcement. Our runtime-only trial reused the identical 0.7.7 signed control; neither the managed binary nor export stack was upgraded.
- Among the [five post-0.7.8 commits through `305cd673`](https://github.com/NVIDIA/hyperflare-inference/compare/v0.7.8...305cd673), [#1295](https://github.com/NVIDIA/hyperflare-inference/pull/1295) prunes unused Blackwell kernels at export, not from the active decode path. This is a potential artifact size improvement, not a demonstrated speedup on the existing cores.
- The updated [NVFP4 Glimmer recipe #571](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) still reports a first-position mismatch. The [catalog merge after the pin](https://github.com/local-inference-lab/hyperflare-recipes/compare/971c64bc9a91...27ce184ecc) did not change the Glimmer or DFlash paths. [Multimodal #588](https://github.com/local-inference-lab/hyperflare-recipes/pull/588) reports a different first-token mismatch on an RTX 5090. Neither qualifies the modified checkpoint on GB10.
- [MiaAI-Lab's Spark port](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) uses **TensorFold** (Zig/CUDA), not TensorFlow. Its reported 52.9 tok/s is SparkDash prose on official weights at top-k 20, with a 63-node coupled tree and dynamic FP8 storage. Our top-k 64 mixed workload, modified weights and Hyperflare chain verifier are different. The published figure is not an A/B. The pinned recipe already separates sliding and global storage. The tree would need branch-specific attention, sampling and accepted-path KV commits, not a larger row limit. No engine swap or reduced KV precision was used here.
- [TandemEngine's GB10 measurements](https://github.com/TandemLLM/TandemEngine/blob/main/docs/speculative-decoding.md) motivate measuring round cost rather than assuming it scales with rows. [ForeSpark](https://arxiv.org/abs/2611.13442) jointly budgets drafting and verification at load. The [NVIDIA forum comparison](https://forums.developer.nvidia.com/t/387338) also shows different winners across concurrency on another checkpoint. These informed the single-lane widths and confidence measurements here, not a promise that gains on Qwen, another GPU or a busy queue transfer to Glimmer.
