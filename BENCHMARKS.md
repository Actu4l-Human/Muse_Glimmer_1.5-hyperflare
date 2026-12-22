# Muse Glimmer 1.5 performance and qualification

Measured on a single NVIDIA GB10 (SM121, Linux arm64) with [Bzzimmy's 30B NVFP4 Uncensored revision `68330ef0`](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored/tree/68330ef0ef16e86511b56b780a9f02885960f5d3), [Meta's NVFP4 assistant `29586efd`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43), [Hyperflare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/v0.7.7) and [Glimmer recipe `971c64bc`](https://github.com/raphaelamorim/hyperflare-recipes/tree/971c64bc9a9156ecff6aa380c1b6b9014285cf42). These are local measurements, not results for the stock model or estimates from other machines. See [README](README.md) for launch, privacy and rollback instructions.

## What to use

Keep the existing uncensored weights, BF16 KV, 2,048-token prefill and `control` as the single-user default. [Try `verify`](README.md#verification-width-and-assistant-projection) for a small, repeatable speed gain (about 1–2% on the matched mixed prompts). [Tree verification](#signed-single-user-results) had a larger upside but lost on some seeds and regressed on constrained JSON. **`fixed64` is the best tested Hyperflare compromise for four simultaneous users.** It more than doubled aggregate throughput on two matched workloads while retaining single-stream performance and passing the served checks. `adaptive` trades some of that gain for no re-export. For eight clients, the separate SGLang backend offered higher aggregate capacity but took longer on cold prompts.

These are fixed-budget throughput tests, not completed answers per second. No tested single stream sustained 50 tok/s mixed. The coding subset cleared 60 tok/s in individual seed groups but not across both groups. No four-client profile sustained 100 tok/s on the original mix, and no cold 128K run reached the 70 s goal. Identical 8K repeats easily beat the 50% latency-reduction target. **Numerical parity is still open**, so the experiments did not replace the default.

## GB10 tree, projection, fusion and sampling trials

All four opt-in profiles used separate signed 28-graph exports of the same checkpoint pair, BF16 target KV, four export slots and a 2,048-token prefill chunk. Each started from the control's tuning data. The `w4a16` export also measured nine candidates during preparation; the other three reported no new measurements. One active request, no CPU or disk prefix cache, fresh scheduler costs per launch. For preparation and range limits see [GB10 trials](README.md#gb10-verification-and-sampling-trials).

### Kernel and path checks

- **Coupled tree:** `scripts/study.sh --profile tree --tokens 128 --receipt work/tree-paths.json` ran four eager prompts. Of 457 alternate leaves across 131 rounds, 32 were selected. Mean output was 3.985 tokens/round. The first selected branch of each prompt was replayed as a linear path through the same decoder. Across 19 committed input positions, logits, hidden and assistant context values matched exactly; all 52 layers had zero committed KV mismatches and zero changes in uncommitted rows. Separate CUDA tests compared both attention modes against a parent-walking PyTorch reference, including ring wrap, ragged batches, page boundaries, sibling isolation and graph replay. This does not prove full-distribution equivalence or parity with Transformers.
- **W4A16:** `scripts/projections.sh --profile w4a16 --receipt work/w4a16.json` compared layer-zero checkpoint weights against the signed control tactics: 16 rows, 64 output columns per CTA, four warps, split-K 1 and 4. All BF16 bits matched over zero, small, unit, large and row-impulse inputs, with additional checks for reciprocal scaling and stock dispatch on strided and 15-row inputs. Four warmups, then 21 shuffled CUDA graph timings per case. Median QKV/gate latency improved **152.10 → 135.39 µs warm** but regressed **197.54 → 219.46 µs** after a 128 MiB flush. The output projection took 30.72 → 30.72 µs warm and 138.27 → 137.12 µs flushed. These are isolated kernel medians, not per-token savings.
- **Signed dispatch:** separate `scripts/profile.sh PROFILE NEW_DIRECTORY` Nsight traces confirmed the common tree graph ran planning and routing plus 52 split-attention and 52 merge kernels. The W4A16 graph ran 52 specialized QKV/gate and 52 output kernels after the draft walk, **plus five** matching assistant kernels before it. The fused graph ran 39 sliding-window and 13 global KV fusions, cutting the common graph from 1,818 kernels to 1,406. Fused staging, real paged attention, accepted-prefix writes and changed-metadata replay passed the focused CUDA comparisons. Eager checks do not establish bitwise equivalence of the compiled service. No profiled run was used for throughput.

### Signed single-user results

Four serial requests per repetition (two code, two prose), `low` effort, temperature 1, top-k 64 and top-p 0.95 unless noted. The 128- and 320-token matrices reversed profile order. We then swapped the seed blocks between lengths for `tree` and ran separate sampling trials. Across these 22 launches, excluding one warmup each, **212 requests generated 45,568 tokens** with no prefix hits or sampling clamps. All reached the token limit. Sampled SM clocks were 2,086–2,093 MHz; peak 75 °C.

```sh
# Stop serving first. Prepare each signed profile once; see README.
export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
measure() {
  scripts/benchmark-matrix.sh --clients 1 --modes decode --scheduler-detail --no-scheduler-cost-cache \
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

**Behavior:** `scripts/benchmark-matrix.sh --clients 1 --modes quality --sizes 1024,8192 --answer-tokens 1024 --reps 1 --seed 9187 --no-scheduler-cost-cache --profiles tree,w4a16,attn-kv,verify` exited 1. `tree` passed 11/12, missing only the exact `station` value. The other three passed 12/12, as did `control` and `sampling` in the separate policy runs. No errors, blank answers or truncation. The named tool and all retrieval positions passed on every profile.

Repeating the strict JSON case alone with fresh salts at seeds 9187–9191 gave **5/5 on control vs 3/5 on tree**. Both misses returned `Kestrel station` instead of `Kestrel`. The tree export disables asynchronous grammar delivery for branch safety. The server reported zero draft tokens on all five schema calls, vs 165–330 on control. Median request time rose from **1.63 to 9.91 s** and pooled server decode fell from 78.95 to 11.45 tok/s. This is a measured cost of the constrained path, not evidence that an alternate leaf produced the wrong field. Keep `tree` out of structured-output workloads. The separate [independent reference](#independent-nvfp4-packing-and-accumulation) still fails its strict first-position check.

## Single-user verification and assistant results

**`verify` was fastest at both lengths in this earlier comparison.** It combined compact 16-row MLP projections, BF16 SwiGLU packing and live sliding-window staging. Its fixed-width rounds took about 2% less GPU time for essentially the same number of emitted tokens. `dynamic` used the **same signed core** with adaptive verification. `hidden` changed only the assistant's selector projection relative to `control`. Neither beat `verify` overall.

```sh
# With serving stopped and the control, verify and hidden cores prepared:
export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
for profiles in control,verify,dynamic,control control,hidden,control; do
  scripts/benchmark-matrix.sh --clients 1 --profiles "$profiles" --modes decode \
    --tokens 128 --reps 2 --seed 9187 --scheduler-detail --no-scheduler-cost-cache
done
scripts/benchmark-matrix.sh --clients 1 --profiles control,hidden,dynamic,verify,control --modes decode \
  --tokens 320 --reps 3 --seed 16600 --scheduler-detail --no-scheduler-cost-cache
scripts/benchmark-matrix.sh --clients 1 --profiles control,verify,dynamic,hidden --modes quality \
  --sizes 1024,8192 --answer-tokens 1024 --reps 3 --seed 9187 --no-scheduler-cost-cache
```

For the 0.7.8 rows, repeat each length and the quality run with just `--profiles control`, adding `--runtime 0.7.8` and the [separately verified `FLARE_BIN`](README.md#verification-width-and-assistant-projection). Export and core are still from 0.7.7. Both new exports started from the same 198 tuning records. All had four slots at export, one active request, BF16 KV and 2,048-token prefill. There were 28 graphs for `hidden`, 30 for `verify` including the extra 4- and 8-row graphs.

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

- **Verification.** In a separate `scripts/profile.sh verify` Nsight capture, the common graph (23 launches) ran 104 compact K512 MLP kernels and 39 live-window kernels. Fusion removed the 52 standalone activations, bringing the graph from 1,818 to 1,766 kernels. Median span was 88.85 ms; mean proposal and target regions were 11.71 and 77.09 ms. The MLPs alone still took 53.58 ms, comparable to the earlier 53.49 ms control trace. The trace confirms dispatch, not a 2% improvement in the MLPs alone. Four less frequent launches retained the original dense and activation kernels.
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

For repeatable short sessions use `PARALLEL=1 PREPARE=0 ./start.sh --profile control --no-scheduler-cost-cache` with the service stopped. It leaves saved costs intact but requires new discovery. This fixed **that outlier** on this workload, not steady-state decode; even the accepted lengths varied with scheduling. Do not discard slow samples or assume the same tradeoff for long contexts or concurrent clients.

## Matched single-user trials

**Keep `control`.** `tuned-window` was fastest at both lengths, but the gain after prefill was less than 1%. `projection` was close behind. The larger `distilled` assistant update reduced throughput. All three remain opt-in.

Unlike the [one-slot trials](#single-user-kernel-and-assistant-trials), these signed exports kept the original four slots, 2,048-token prefill chunk, 15 drafts, fixed 16-row verification, BF16 KV and autotuning policy. Each built 28 graphs using a private snapshot of the same 198 control tuning records. The export logs showed no new tactic races. The control manifest matched the earlier trial; each profile's manifest matched across both lengths and quality testing.

```sh
# Prepare the three profiles as in README, then run with serving stopped.
(
  export PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 PREFIX_CACHE_MEMORY_GIB=0 PREFIX_CACHE_DISK_GIB=0
  scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes decode --tokens 128 --seed 9187 \
    --profiles control,tuned-window,projection,distilled,control
  scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes decode --tokens 320 --seed 16600 \
    --profiles control,distilled,projection,tuned-window,control
  scripts/benchmark-matrix.sh --clients 1 --reps 3 --modes quality --sizes 1024,8192 \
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

- **Compact K512 projections:** `scripts/projections.sh` tested both 16-row layer-zero MLP shapes at input scales 1/32, 1 and 4. All four occupancy choices matched the control's BF16 output bits. In the confirmation run (four warmups, 21 shuffled, L2-flushed samples per tactic), the selected occupancy of one took 728.74 vs 731.23 µs for gate/up and 401.38 vs 408.51 µs for down. These are kernel medians, not generation rates.
- **Signed graph dispatch:** `scripts/profile.sh` on `control`, `projection` and `tuned-window` captured 23 launches of each most frequent speculative graph, 1,818 kernels per launch. Median spans were 89.06, 88.78 and 88.62 ms respectively. All 104 dense MLP calls used compact K512 on the common `projection` graph (53.00 ms mean sum vs 53.49 ms for control); the two less frequent graphs retained the original kernels. `tuned-window` ran 39 live-window kernels per replay. Node tracing includes warmup and is separate from throughput testing.
- **DFlash2:** the [distillation commands](README.md#offline-diagnosis-and-profiling) fit 4,096 rank-eight successor-table parameters on 8,179 reached positions from 64 synthetic prompts. Another 16 prompts (2,058 positions) selected epoch 1 of 12. Even this best epoch missed the original answer-weighted overlap, 65.40% vs 65.47%. In fresh eager rounds on the four benchmark prompts twice, tokens/round fell from 3.80 to 3.39. The signed runs also needed more rounds. This was a targeted assistant update, not a retrain of the 30B model.

## Single-user kernel and assistant trials

**Keep `control`.** The two control runs pooled to 42.60 tok/s. The best new export, `window`, delivered 39.71 tok/s. It was only 0.5% above the pooled one-slot baseline (39.49 tok/s), well inside the repetition ranges. No candidate earned a default change.

```sh
# With serving stopped, prepare the seven separate trials once.
for p in solo swiglu window norm-rope fused calibrated selector; do
  scripts/prepare.sh --profile "$p" || break
done
profiles=control,solo,swiglu,window,norm-rope,fused,calibrated,selector
PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 scripts/benchmark-matrix.sh \
  --profiles "$profiles,solo,control" --clients 1 --modes decode --reps 3 --tokens 128 --seed 9187
PARALLEL=1 PREPARE=0 HF_HUB_OFFLINE=1 scripts/benchmark-matrix.sh \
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
scripts/study.sh --profile solo --fit work/adapter.json --receipt work/solo-study.json --tokens 128 --reps 2
for p in calibrated selector; do
  scripts/study.sh --profile "$p" --receipt "work/$p-study.json" --tokens 128 --reps 2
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
for p in control solo fused; do scripts/profile.sh "$p" "work/trace-$p"; done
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

The reference uses Transformers eager attention and checkpoint-prescribed NVFP4 projection arithmetic. The candidate uses target-only TP1 uncompiled forwards with BF16 KV. Neither DFlash2 nor a compiled experimental core was involved. The [upstream recipe](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) also reports open numerical parity. Correct answers on a behavioral suite cannot substitute for numerical parity.

### First-position isolation

```sh
scripts/qualify.sh --numerical --numerical-mode trace --receipt work/trace-rows.json
scripts/qualify.sh --numerical --numerical-mode long --receipt work/control-long.json
for p in swiglu norm-rope fused; do
  scripts/qualify.sh --numerical --numerical-profile "$p" --receipt "work/$p-numerical.json"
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

Run `scripts/precision.sh --receipt work/precision.json` with the server stopped and a fresh output path. This first-position diagnostic reads the actual layer inputs and packed activation scratch from the uncompiled TP1 BF16-KV target. It decodes checkpoint weights independently, using explicit E2M1 and E4M3FN tables, FP64 dot products, and nearest-even rounding. It does **not** change the serving kernels or the qualification reference. Three warm uninstrumented observations and the instrumented one produced identical logits.

- **Activation packing:** across 104 MLP inputs the software model that rounds intermediate operations to FP32 matched **all 1,384,448 E2M1 values and 86,528 scale bytes**. Choosing nearest-even at exact physical thresholds instead changed 1,155 values and 105 scales. Higher precision is not the same as reproducing GPU arithmetic.
- **Accumulation:** holding the actual pack and FP32 output scale fixed, a single rounding from FP64 to BF16 differed at 16 output values across the 156 MLP projections. Rounding the FP64 sum to FP32, multiplying by the scale in FP32, then casting to BF16 matched every value. That result does not uniquely identify the hardware accumulation order. For the 261 W4A16 projections (including the vocabulary head), the same FP32 epilogue still left **951 differing BF16 values at 201 sites**, starting in layer 0. The first attention differences occur before activation packing in the MLP.
- **Full trajectory:** the separate one-row Transformers replay with exact-threshold software packing, FP64 dots and single BF16 rounding selected token **1890** versus native **2084**, cosine **0.981584**. It shares non-projection operations with Transformers. The unchanged strict five-row comparison still selected **2182** versus **2084**, cosine **0.980453**. Both miss the 0.99 and top-1 requirements. The staged packing result above is a same-input comparison, not a new passing trajectory.

One GB10 run took 102.4 s for the paired checkpoint reads and comparisons, 96.2 s for the independent reference and 96.4/99.1 s for the pinned five-/one-row references, including weight I/O. The warmed native observation took a median 157.6 ms (155.3–159.0 ms), including request reset and transfer. These are diagnostic costs, **not** decode rates or a kernel speed comparison.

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

Stable reduction removed the observed shape sensitivity but was **not** more accurate against rounded FP64. `scripts/qualify.sh --numerical --numerical-profile stable` ran on the uncompiled target. All top-1 predictions matched the unchanged independent reference, including **2182** at position one. The first cosine fell from 0.980453 to **0.975051** (maximum absolute logit error 5.203125); this still fails the 0.99 gate. The remaining short comparisons passed (minimum 0.990557), as did the long 2,048/4,096-token checks (minimum 0.996975). Both the original `trace` and `stable` commands exited 1. Stable arithmetic is diagnostic only, not used by any signed profile.

## Applicability of upstream changes

- [Recipes #554](https://github.com/local-inference-lab/hyperflare-recipes/pull/554) uses EXL3 trellis weights for its SM121 wide projections and vocabulary head. Those kernels cannot consume this ModelOpt NVFP4 checkpoint as-is. The matching NVFP4 assistant, 15-draft baseline and top-64 sampling are already in use. Fused Q/K normalization and rotary position encoding are relevant operations, but the [pinned attention code](https://github.com/raphaelamorim/hyperflare-recipes/blob/971c64bc9a9156ecff6aa380c1b6b9014285cf42/hyperflare_recipes/recipes/muse_glimmer/attention.py) combines rotary sliding-window layers and position-free global layers. This study does not claim the EXL3 kernel results.
- [Hyperflare 0.7.8](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.8) includes [#1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113) for a new short request arriving **behind** a decoder, [#1264](https://github.com/NVIDIA/hyperflare-inference/pull/1264) for model-opened reasoning delimiters and [#1291](https://github.com/NVIDIA/hyperflare-inference/pull/1291) for doubled bare-tool names in ATEM. The last one is relevant to Glimmer. These changes do not establish hard reasoning budgets or strict ATEM argument enforcement. Our runtime-only trial reused the identical 0.7.7 signed control; neither the managed binary nor export stack was upgraded.
- Among the [five post-0.7.8 commits through `305cd673`](https://github.com/NVIDIA/hyperflare-inference/compare/v0.7.8...305cd673), [#1295](https://github.com/NVIDIA/hyperflare-inference/pull/1295) prunes unused Blackwell kernels at export, not from the active decode path. This is a potential artifact size improvement, not a demonstrated speedup on the existing cores.
- The updated [NVFP4 Glimmer recipe #571](https://github.com/local-inference-lab/hyperflare-recipes/pull/571) still reports a first-position mismatch. The [catalog merge after the pin](https://github.com/local-inference-lab/hyperflare-recipes/compare/971c64bc9a91...27ce184ecc) did not change the Glimmer or DFlash paths. [Multimodal #588](https://github.com/local-inference-lab/hyperflare-recipes/pull/588) reports a different first-token mismatch on an RTX 5090. Neither qualifies the modified checkpoint on GB10.
- [MiaAI-Lab's Spark port](https://github.com/MiaAI-Lab/Muse-Glimmer-1.5-DGX-Spark) uses **TensorFold** (Zig/CUDA), not TensorFlow. Its reported 52.9 tok/s is SparkDash prose on official weights at top-k 20, with a 63-node coupled tree and dynamic FP8 storage. Our top-k 64 mixed workload, modified weights and Hyperflare chain verifier are different. The published figure is not an A/B. The pinned recipe already separates sliding and global storage. The tree would need branch-specific attention, sampling and accepted-path KV commits, not a larger row limit. No engine swap or reduced KV precision was used here.
- [TandemEngine's GB10 measurements](https://github.com/TandemLLM/TandemEngine/blob/main/docs/speculative-decoding.md) motivate measuring round cost rather than assuming it scales with rows. [ForeSpark](https://arxiv.org/abs/2611.13442) jointly budgets drafting and verification at load. The [NVIDIA forum comparison](https://forums.developer.nvidia.com/t/387338) also shows different winners across concurrency on another checkpoint. These informed the single-lane widths and confidence measurements here, not a promise that gains on Qwen, another GPU or a busy queue transfer to Glimmer.
