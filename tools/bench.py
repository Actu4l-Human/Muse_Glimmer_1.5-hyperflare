#!/usr/bin/env python3
"""Prefill and decode benchmark against the running server.

Each prefill row uses different random prose. The benchmark rejects cache reuse beyond the shared chat template prefix
(44 tokens on v1.1.4). With --seed, the prompts also match across invocations: use a cold prompt cache when repeating a seed.
Reports server prefill seconds and throughput over prompt tokens minus cached tokens, client TTFT, and server decode rate.

Usage: tools/bench.py [label] [--seed N] [--strict-sampling]
API_URL defaults to http://127.0.0.1:$PORT with PORT 8888. DECODE_ONLY=1 skips prefill. API_KEY, when set, is sent
as a bearer token by tools/client.py, which checks the address, uses no proxy, and never follows a redirect.
An incomplete, erroneous or non-SSE stream is not a timing.
"""
import http.client
import math
import os
import random
import statistics
import sys
import time

import client

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point "
         "home water room mother area money story fact month lot right study book eye job word business issue "
         "side kind head house service friend father power hour game line end member law car city community name "
         "president team minute idea kid body information back parent face others level office door health person "
         "art war history party result change morning reason research girl guy moment air teacher force education "
         "river mountain signal engine garden theory market winter method bridge letter window voice paper field").split()
SIZES = [(8_000, 1), (16_000, 1), (32_000, 1), (64_000, 1)]
# The engine resumes a new conversation from the chat template's opening, which every prompt shares (44 tokens on v1.1.4).
# A prompt of random prose that reuses more than this has hit the prompt cache, and its prefill time says nothing about prefill.
MAX_SHARED_PREFIX = 256
_MATCHED_TOP_P, _MATCHED_TOP_K = 0.95, 20
_CODE_TEMPERATURE, _CHAT_TEMPERATURE = 0.7, 1.0


def prose(tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    while len(out) < tokens * 0.72:          # ~1.14 tokens a word: the prompt comes out at ~0.82 x tokens
        sentence = [rng.choice(WORDS) for _ in range(rng.randint(6, 16))]
        out += sentence[:-1] + [sentence[-1] + "."]
    return " ".join(out)


def check_fresh(rs: list) -> None:
    """Exit if a prompt of `rs` (results of run) reused more than the template's opening from the prompt cache. Explicit
    checks, not assertions: they hold under `python -O`, and a count that is not a whole number is never compared."""
    for row in rs:
        cached, prompt = row.get("cached"), row.get("prompt_tokens")
        if type(prompt) is not int or prompt <= 0 or type(cached) is not int or not 0 <= cached <= prompt:
            sys.exit("invalid prompt/cache counts: cannot tell whether the prompts are fresh")
        if cached > MAX_SHARED_PREFIX:
            sys.exit(f"prompt cache hit ({cached} tokens reused, more than the {MAX_SHARED_PREFIX} the chat template "
                     "shares): prompts are not fresh")


def prefilled(r: dict) -> int:
    """The prompt tokens the server prefilled: all but the cached ones."""
    return r["prompt_tokens"] - r["cached"]


def _finite_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # a JSON integer can exceed floating-point range
        return False


def _sampling_request(temperature, seed):
    fields = {} if temperature is None else {"temperature": temperature}
    if seed is not None:
        fields.update(seed=seed, top_p=_MATCHED_TOP_P, top_k=_MATCHED_TOP_K)
    return fields


def print_sampling(seed: int | None, *, strict=False) -> None:
    """Print requested and model-card-implied settings before any timed request."""
    if seed is None:
        print("sampling requested: temperature=0 for single code and bursts; single chat/prefill omit temperature; "
              "top_p, top_k and seed omitted")
    else:
        print(client._one_line(f"sampling requested (matched): temperature={_CODE_TEMPERATURE} for code/bursts, "
                               f"temperature={_CHAT_TEMPERATURE} for single chat and prefill; "
                               f"top_p={_MATCHED_TOP_P}, top_k={_MATCHED_TOP_K}, "
                               f"seed={seed} (base; add the repetition index for prefill and decode; "
                               "clients in the same burst share a seed)", None))
        print("matching --seed runs on the same server requires a cold prompt cache")
    print("thinking requested: off (chat_template_kwargs.enable_thinking=false)")
    metadata = client.model_sampling(lookup=strict)
    for label, temperature in (("code/bursts", 0 if seed is None else _CODE_TEMPERATURE),
                               ("single chat/prefill", None if seed is None else _CHAT_TEMPERATURE)):
        request = _sampling_request(temperature, seed)
        rows = client.sampling_summary(request, metadata=metadata)
        if label == "code/bursts":
            defaults = [f"{f}={r['default']}" for f, r in rows.items() if r['default'] is not None]
            ranges = [f"{f}={r['bounds']}" for f, r in rows.items() if r['bounds'] is not None]
            print(client._one_line("sampling advertised defaults: " + (", ".join(defaults) or "unknown"), None))
            print(client._one_line("sampling advertised ranges: " + (", ".join(ranges) or "unknown"), None))
        implied = [f"{f}={r['implied']} ({r['status']})" if r['implied'] is not None else f"{f}=unknown"
                   for f, r in rows.items()]
        print(client._one_line(f"sampling implied by /v1/models ({label}): " + ", ".join(implied), None))
        if strict:
            client.check_sampling(request, strict=True, metadata=metadata)
    print("effective sampling is not confirmed by generation replies")
    print("timing: prefill is server time for uncached tokens; TTFT is client request start to first content or reasoning; "
          "native server decode rate uses inter-token intervals (generated tokens minus one)")


def run(prompt: str, max_tokens: int, temperature=None, *, seed: int | None = None) -> dict:
    """Time one streamed request. Callers resolve the model first and choose the workload temperature in matched mode."""
    body = {"model": client.model_id(), "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}, **_sampling_request(temperature, seed)}
    start, first, tf, usage, timings = time.perf_counter(), None, {}, {}, {}
    try:
        with client._open("/v1/chat/completions", body, 3600) as response:
            for chunk in client.stream_events("/v1/chat/completions", response):
                delta = (chunk["choices"][0].get("delta") or {}) if chunk.get("choices") else {}
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter()
                # Runtime stats and usage can arrive in separate chunks.
                tf = chunk.get("tensorfold") or tf
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                usage = chunk.get("usage") or usage
        if first is None:
            sys.exit("the stream carried no output token")
        if timings:
            # Hyperflare measures prefill and the intervals *between* generated tokens in ms.
            # usage.prompt_tokens already includes cached tokens; timings.prompt_n does not.
            tf = {"tokens_per_second": timings.get("predicted_per_second"), "cached": timings.get("cache_n")}
            if "predicted_n" in timings:
                tf["predicted_n"] = timings["predicted_n"]
            for field, name in (("prompt_ms", "prefill_seconds"), ("predicted_ms", "seconds")):
                ms = timings.get(field)
                if _finite_number(ms) and ms > 0:
                    tf[name] = ms / 1000
        return normalize(tf, usage, first - start)
    except client.ApiError as exc:
        sys.exit(str(exc))
    except (OSError, http.client.HTTPException) as exc:
        sys.exit(f"the stream did not complete ({type(exc).__name__})")


def normalize(tf: dict, usage: dict, ttft: float) -> dict:
    """Combine server timings in seconds with OpenAI token usage, retaining older receipt formats."""

    def pick(*names):
        return next((tf[n] for n in names if tf.get(n) is not None), None)

    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = tf.get("cached")
    completion = usage.get("completion_tokens", tf.get("completion_tokens"))
    rate = pick("tokens_per_second", "decode_tps")
    elapsed = pick("decode_seconds", "decode_s")
    # Current native `seconds` times the tokens after the first. Keep the legacy full-count fallback.
    legacy = elapsed is not None
    if not legacy:
        elapsed = tf.get("seconds")
    count = completion if legacy else tf.get("predicted_n", completion)
    if (rate is None and type(count) is int and count > (0 if legacy else 1) and _finite_number(count)
            and _finite_number(elapsed) and elapsed > 0):
        rate = (count if legacy else count - 1) / elapsed
    return {"prompt_tokens": usage.get("prompt_tokens", tf.get("prompt_tokens")),
            "completion_tokens": completion, "cached": cached,
            "prefill_s": pick("prefill_seconds", "prefill_s"),
            "decode_tps": rate, "decode_s": elapsed, "ttft": ttft}


def main() -> None:
    p = client.ArgumentParser(description="Benchmark prefill and decode with thinking disabled.")
    p.add_argument("label", nargs="?", default="run")
    p.add_argument("--seed", type=int, metavar="N", help="match sampling and prefill prompts across runs (nonnegative)")
    p.add_argument("--strict-sampling", action="store_true", help="refuse clamped or unverifiable sampling before timing")
    args = p.parse_args()
    seed = args.seed
    if seed is not None and seed < 0:
        p.error("--seed must be nonnegative")
    try:
        client.model_id()  # the server and the model are checked and named before anything is timed
        print(f"== {client._one_line(args.label, limit=None)}")
        print_sampling(seed, strict=args.strict_sampling)
    except client.ApiError as exc:
        sys.exit(str(exc))
    prompt_seed = time.time_ns() if seed is None else seed
    for tokens, runs in ([] if os.environ.get("DECODE_ONLY") else SIZES):
        rs = []
        for i in range(runs):
            prompt = prose(tokens, prompt_seed) + "\n\nSummarize the text above in one sentence."
            prompt_seed += 1  # vary the prefix even when the token size or sampling seed is reused
            rs.append(run(prompt, 16, None if seed is None else _CHAT_TEMPERATURE,
                          seed=None if seed is None else seed + i))
        missing = [k for k in ("prompt_tokens", "cached", "prefill_s") if any(r[k] is None for r in rs)]
        if missing:
            sys.exit(f"the server's reply carries no {', '.join(missing)}: this script does not know its stats layout")
        check_fresh(rs)
        if not all(_finite_number(r["prefill_s"]) and r["prefill_s"] > 0 for r in rs):
            sys.exit("the server's reply carries an invalid prefill duration")
        n = statistics.median(r["prompt_tokens"] for r in rs)
        tps = statistics.median(prefilled(r) / r["prefill_s"] for r in rs)
        shared = statistics.median(r["cached"] for r in rs)
        pre = statistics.median(r["prefill_s"] for r in rs)
        ttft = statistics.median(r["ttft"] for r in rs)
        each = ", ".join("%.2f" % r["prefill_s"] for r in rs)
        print(f"prefill {n:>7,.0f} tok: {pre:7.2f} s  {tps:6.0f} tok/s  TTFT {ttft:6.2f} s"
              f"  ({shared:,.0f} cached; {runs} run{'s' if runs > 1 else ''}, each {each} s)")
    for name, prompt, temp in (("code", "Write a Python quicksort with docstring and tests.",
                               0 if seed is None else _CODE_TEMPERATURE),
                               ("chat", "Explain why the sky is blue in a few paragraphs.",
                               None if seed is None else _CHAT_TEMPERATURE)):
        tps = [run(prompt, 256, temp, seed=None if seed is None else seed + i)["decode_tps"] for i in range(5)]
        if not all(_finite_number(v) and v > 0 for v in tps):
            sys.exit("the server's reply carries no decode speed: this script does not know its stats layout")
        print(f"decode {name:12s}: {statistics.median(tps):5.1f} tok/s (median of 5)")


if __name__ == "__main__":
    main()
