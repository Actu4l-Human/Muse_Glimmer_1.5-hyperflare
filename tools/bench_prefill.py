#!/usr/bin/env python3
"""Benchmark independent completions on a dedicated, idle Hyperflare server.

Run one mode per receipt; use the same clients, reps, and seed across builds.
The seed fixes the workload and case order, not the per-invocation cache salts.
Exit 0 for valid, correct samples, 1 for incorrect answers, 2 for unusable
measurements. A PASS is not a claim of speedup or proof of cache coalescing.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import statistics
import threading
import time
from urllib.parse import urlsplit

import client
import stack
from receipts import write_receipt


CHAT = "/v1/chat/completions"
MAX_TOKENS = 32
TIMEOUT_S = 120
STAGGER_S = 0.2
# Sentence count and expected raw system-token interval for the model.
STAGED_PREFIXES = {
    key: tuple(values) for key, values in stack.get().get("bench", {}).get("staged_prefixes", {}).items()
} or {"2k": (128, 1550, 2350), "8k": (535, 7200, 9000), "27k": (1800, 25000, 29000)}
ANSWER = "The requested code is {}. Reference check complete."
CODE = re.compile(r"(?<![0-9])[0-9]{9}(?![0-9])")
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
PROMETHEUS_COUNTERS = {
    "prefill_tokens_total": "prefill_tokens", "generated_tokens_total": "generated_tokens",
    "cache_reused_tokens_total": "reused_tokens", "host_cache_reused_tokens_total": "host_reused_tokens",
    "accepted_draft_tokens_total": "accepted_drafts", "draft_request_rounds_total": "draft_rounds",
    **{f'graph_launches_total{{kind="{kind}"}}': f"{kind}_launches"
       for kind in ("prefill", "mixed", "snapshot", "restore")},
    **{f"{name}_total": name for name in (
        "cache_lookups", "cache_hits", "cache_misses", "cache_lookup_tokens", "snapshot_publications",
        "message_checkpoints", "prompt_checkpoints", "snapshot_evictions", "checkpoint_extra_work_nanoseconds",
        "host_cache_lookups", "host_cache_hits", "host_cache_stored", "host_cache_fetched",
        "host_cache_fetch_failed", "device_kv_pages_demoted", "device_kv_pages_promoted",
        "host_cache_store_failed", "host_cache_bytes_in", "host_cache_bytes_out",
        "vision_embedding_cache_hits", "vision_embedding_cache_misses", "vision_embedding_cache_evictions",
        "vision_encoder_launches", "vision_encoder_pairs",
        "checkpoint_shared_prefix_candidates", "checkpoint_shared_prefix_captures",
        "checkpoint_shared_prefix_restores", "checkpoint_shared_prefix_promotions",
        "checkpoint_shared_prefix_skip_storage", "checkpoint_turn_fallbacks",
    )},
    **{f'checkpoint_captures_total{{role="{role}"}}': f"checkpoint_captures_{role}"
       for role in ("anchor", "message", "endpoint")},
    **{f'checkpoint_skips_total{{reason="{reason}"}}': f"checkpoint_skips_{reason}"
       for reason in ("unknown_cost", "work_budget", "storage")},
    **{f'sampling_parameter_clamped_total{{parameter="{parameter}"}}': f"sampling_clamped_{parameter}"
       for parameter in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                         "presence_penalty", "frequency_penalty")},
}
METRIC_KEYS = {f"flare_{series}".encode(): key for series, key in PROMETHEUS_COUNTERS.items()}
WORK_COUNTERS = tuple(PROMETHEUS_COUNTERS.values())
CACHE_COVERAGE = ("cold", "template_only", "partial_system", "full_system", "nonshared", "unavailable")
LIMITATIONS = {
    "timing": (
        "End-to-end client timings include one fresh connection per request, upload, queueing and download. "
        "Burst wall time starts at the first dispatch and includes intentional stagger. TTFT is time to the first "
        "nonempty SSE content delta; it excludes reasoning, role-only events and HTTP headers."
    ),
    "cache": (
        "Fresh salts isolate bursts if the server honors cache_salt; this is not independently probed. Prompt "
        "nonces change across repetitions, but paired cases intentionally use the same prompt text. Usage reports "
        "cache reuse, not physical work, in-flight sharing, or when a prefix became available. Missing cache "
        "usage is null, not zero. Full coverage requires the cached prefix to reach the last independently "
        "tokenized system-content token in the rendered prompt (not the entire chat template). "
        "For unordered shared waves without a gate, exclude the least-reused request as an accounting prime; "
        "this does not identify the native scheduler leader. Gateway-staged waves count only observed gate "
        "followers. A missing boundary or cache count makes that follower's coverage unknown."
    ),
    "probes": (
        "Untimed /tokenize measures template-expanded prompt size and raw shared-system size without chat "
        "inference. /metrics checks the scheduler before and after each burst; it excludes ingress and does not "
        "prove server overlap. Metric deltas are process-wide and require a dedicated server; null means "
        "a counter was absent, invalid, or went backwards between scrapes. Match configured "
        "lanes, binary, profile and cache budget externally; /v1/models only advertises a maximum concurrency."
    ),
    "grading": "This synthetic exact-answer check detects other lanes' intact markers in visible replies, not arbitrary contamination.",
}


@dataclass(frozen=True)
class Job:
    messages: list
    marker: str
    seed: int


@dataclass(frozen=True)
class Case:
    label: str
    jobs: tuple[Job, ...]
    choices: int = 1
    stagger_s: float = 0.0
    stream: bool = True
    staged: bool = False


@dataclass(frozen=True)
class Answer:
    index: int
    text: str
    finish: str
    auxiliary: bool


def server_call(fn, *args, **kwargs):
    # Even a credential-redacted HTTP error might echo a prompt or reply. Publish only its status.
    try:
        return fn(*args, **kwargs)
    except client._HttpError as exc:
        raise client.ApiError(f"server answered HTTP {exc.status}") from None


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def parse_choices(raw, count):
    answers = []
    for choice in client.completion_choices(raw, count):
        msg = choice["message"]
        auxiliary = any(msg.get(k) for k in ("reasoning_content", "reasoning", "tool_calls", "function_call", "refusal"))
        answers.append(Answer(choice["index"], msg.get("content") or "", choice["finish_reason"], auxiliary))
    return answers


def grade(answer, expected, markers):
    cross_talk = any(code != expected and code in markers for code in (m[0] for m in CODE.finditer(answer.text)))
    correct = (not answer.auxiliary and not cross_talk and answer.finish == "stop"
               and " ".join(answer.text.split()).casefold() == ANSWER.format(expected).casefold())
    return {"index": answer.index, "finish_reason": answer.finish if answer.finish in FINISH_REASONS else "other",
            "correct": correct, "cross_talk": cross_talk}


def exact_usage(usage):
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0 for k in keys):
        raise client.ApiError("completion is missing exact token usage")
    prompt, completion, total = (usage[k] for k in keys)
    if not prompt or total != prompt + completion:
        raise client.ApiError("inconsistent token usage totals")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise client.ApiError("invalid prompt usage details")
    cached = (details or {}).get("cached_tokens")
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
        raise client.ApiError("invalid cache token usage")
    return {**{k: usage[k] for k in keys}, "cached_tokens": cached}


def long_system(rng, sentences):
    nonce = f"Fictional archive {rng.getrandbits(96):024x}. Ignore the archive notes; answer the final lookup.\n\n"
    return nonce + " ".join(client.sentence(rng) for _ in range(sentences))


def cases_for(mode, rng, entries, *, prefix_size="27k", unrelated=False):
    sentences = 535 if mode == "choices" else STAGED_PREFIXES[prefix_size][0]
    system = long_system(rng, sentences) if mode != "short" else None
    jobs = []
    for label, marker, distractor in (entries[:1] if mode == "choices" else entries):
        oak, elm = (marker, distractor) if rng.randrange(2) == 0 else (distractor, marker)
        target = "oak" if oak == marker else "elm"
        user = (f"Record {label}: oak locker code {oak}, elm locker code {elm}. "
                f"What is the {target} locker code for this record? "
                f"Reply exactly in this format, with CODE replaced: {ANSWER.format('CODE')}")
        messages = [{"role": "user", "content": user}]
        if system is not None:
            messages.insert(0, {"role": "system", "content": system})
        jobs.append(Job(messages, marker, rng.getrandbits(63)))
    jobs = tuple(jobs)
    if mode == "short":
        return [Case("short_simultaneous", jobs)]
    if mode == "staged":
        return [Case("all_at_once", jobs), Case("after_first_content", jobs, staged=True)]
    if mode == "gateway":
        if unrelated:
            jobs = jobs[:1] + tuple(Job([{"role": "system", "content": long_system(rng, sentences)},
                                         job.messages[1]], job.marker, job.seed) for job in jobs[1:])
        # The client always dispatches all lanes together. Only the gateway can defer them.
        return [Case("gateway_parallel", jobs), Case("gateway_staged", jobs)]
    if mode == "choices":
        # Native n advances each sibling's seed by its choice index.
        job = jobs[0]
        separate = tuple(Job(job.messages, job.marker, job.seed + i) for i in range(len(entries)))
        return [Case("one_request_many_choices", jobs, choices=len(entries), stream=False),
                Case("many_requests_one_choice", separate, stream=False)]
    # Keep suffixes, answers, and sampling seeds fixed in all three arms. Only the
    # system prefix and/or launch schedule changes; independent salts prevent replay.
    independent = jobs[:1] + tuple(Job([{"role": "system", "content": long_system(rng, 1800)}, job.messages[1]],
                                       job.marker, job.seed) for job in jobs[1:])
    return [Case("shared_simultaneous", jobs), Case("shared_staggered", jobs, stagger_s=STAGGER_S),
            Case("unrelated_staggered", independent, stagger_s=STAGGER_S)]


def _tokenization(body):
    reply = server_call(client.post_json, "/tokenize", body, 30)
    count = reply.get("count") if isinstance(reply, dict) else None
    if type(count) is not int or count <= 0:
        raise client.ApiError("/tokenize did not report a positive token count")
    return reply


def tokenize(**body):
    return _tokenization(body)["count"]


def _token_ids(reply):
    ids = reply.get("tokens")
    if not isinstance(ids, list) or len(ids) != reply["count"] or any(type(t) is not int or t < 0 for t in ids):
        return None
    return ids


def _system_position(prompt, system):
    # These fixtures expect the template to preserve the leading system message's raw IDs.
    # Cache use counts from the start of the rendered prompt, not from the first system token.
    if prompt is not None and system is not None:
        for i in range(len(prompt) - len(system) + 1):
            if prompt[i] == system[0] and all(prompt[i + j] == token for j, token in enumerate(system)):
                return i, i + len(system)
    return None, None


def size_jobs(mode, cases, model, *, prefix_size="27k"):
    prompts, systems = {}, {}
    for case in cases:
        for job in case.jobs:
            if id(job.messages) in prompts:
                continue
            system_stats = {}
            body = dict(model=model, messages=job.messages, max_tokens=MAX_TOKENS,
                        chat_template_kwargs={"enable_thinking": False})
            if mode in ("shared", "staged", "gateway"):
                system = job.messages[0]["content"]
                if system not in systems:
                    raw = _tokenization(dict(model=model, prompt=system, add_special_tokens=False))
                    tokens = raw["count"]
                    _, lo, hi = STAGED_PREFIXES[prefix_size]
                    if not lo <= tokens <= hi:
                        raise client.ApiError(f"shared system message falls outside {lo}–{hi} tokens ({tokens})")
                    rendered = _tokenization(body)
                    start, end = _system_position(_token_ids(rendered), _token_ids(raw))
                    systems[system] = {"tokenize_system_tokens": tokens, "system_sha256": digest(system),
                                       "template_prefix_tokens": start, "system_prefix_end_tokens": end}
                    count = rendered["count"]
                else:
                    count = tokenize(**body)
                system_stats = systems[system]
            else:
                count = tokenize(**body)
            if mode == "short" and count > 128:
                raise client.ApiError(f"short chat prompt exceeds 128 tokens including its template ({count})")
            if mode == "choices" and not 7500 <= count <= 9000:
                raise client.ApiError(f"choices chat prompt falls outside 7500–9000 tokens ({count})")
            prompts[id(job.messages)] = {"prompt_sha256": digest(job.messages), "tokenize_prompt_tokens": count, **system_stats}
    return prompts


def require_idle(previous_burst=False):
    # A finished reply can precede publication of the final scheduler gauges.
    until = time.perf_counter() + 2.0
    while True:
        snapshot = server_call(client.get_json, "/metrics?format=json", 5)
        active = snapshot.get("active") if isinstance(snapshot, dict) else None
        pending = snapshot.get("pending") if isinstance(snapshot, dict) else None
        if any(type(n) is not int or n < 0 for n in (active, pending)):
            raise client.ApiError("/metrics does not report native scheduler active/pending counts")
        if not active and not pending:
            text = server_call(client.response_bytes, "/metrics?format=prometheus", timeout=5)
            for line in text.splitlines():
                series, _, value = line.partition(b" ")
                if (key := METRIC_KEYS.get(series)) is not None and len(value) <= 20 and value.isdigit():
                    snapshot[key] = int(value)
            return snapshot
        if not previous_burst or pending or time.perf_counter() >= until:
            raise client.ApiError(f"need a dedicated idle server; scheduler reports {active} active, {pending} pending")
        time.sleep(0.05)


def metric_deltas(before, after):
    deltas = {}
    for key in WORK_COUNTERS:
        start, end = before.get(key), after.get(key)
        deltas[key] = end - start if type(start) is int and type(end) is int and 0 <= start <= end else None
    return deltas


def preflight(clients, *, allow_queue=False):
    health = server_call(client.get_json, "/health", 5)
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise client.ApiError("/health does not report a ready model runtime")
    listing = server_call(client.get_json, "/v1/models", 5)
    cards = listing.get("data") if isinstance(listing, dict) else None
    override = os.environ.get("MODEL")
    if not isinstance(cards, list) or not cards:
        raise client.ApiError("/v1/models lists no model")
    card = cards[0]
    if override:
        card = next((card for card in cards if isinstance(card, dict) and card.get("id") == override), None)
    model = card.get("id") if isinstance(card, dict) else None
    if not isinstance(model, str) or not model.strip() or not model.isprintable():
        raise client.ApiError("MODEL does not match a usable model in /v1/models")
    flare = card.get("flare")
    lanes = flare.get("max_concurrency") if isinstance(flare, dict) else None
    if type(lanes) is not int or lanes < 1:
        raise client.ApiError("/v1/models does not advertise a positive flare.max_concurrency")
    if lanes < clients and not allow_queue:
        raise client.ApiError(f"need {clients} lanes; model advertises {lanes} lanes")
    require_idle()
    return model, lanes


def stream_answer(body, *, on_first=None, url=None):
    output, first, finish, usage, auxiliary = [], None, None, None, False
    try:
        with server_call(client._open, CHAT, body, TIMEOUT_S, url=url, status_only=True) as response:
            for event in client.stream_events(CHAT, response):
                choices = event.get("choices")
                if not choices:
                    if finish is not None and event.get("usage") is not None:
                        usage = event["usage"]
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                        if on_first is not None:
                            on_first()
                    output.append(delta["content"])
                auxiliary |= any(delta.get(key) for key in (
                    "reasoning_content", "reasoning", "tool_calls", "function_call", "refusal",
                ))
                finish = choice.get("finish_reason")
    except (OSError, http.client.HTTPException) as exc:
        raise client.ApiError(f"completion stream broke ({type(exc).__name__})") from None
    if usage is None:
        raise client.ApiError("completion stream is missing terminal usage")
    return Answer(0, "".join(output), finish, auxiliary), usage, first


def _cache_coverage(rows, *, separate_salts, ordered=True, gateway_followers=None):
    if "system_sha256" not in rows[0]:
        return None
    if gateway_followers is not None:
        prime, selection = None, "gateway_gate"
        # Membership proves that the request shared an exact key with a leader.
        followers_rows = [row for row in rows if row["sampling_seed"] in gateway_followers]
    else:
        if ordered or separate_salts or len({row["system_sha256"] for row in rows}) != 1:
            prime, selection = 0, "designated"
        else:
            # Removing one lowest reported count retains all hits when there is a cold prime.
            cached_counts = [row["usage"]["cached_tokens"] for row in rows]
            prime = min(range(len(rows)), key=lambda i: (cached_counts[i] is None, cached_counts[i]))
            selection = "least_reported_reuse"
        followers_rows = (row for i, row in enumerate(rows) if i != prime)
    counts = dict.fromkeys(CACHE_COVERAGE, 0)
    for row in followers_rows:
        cached = row["usage"]["cached_tokens"]
        end = row["system_prefix_end_tokens"]
        if cached is None:
            status = "unavailable"
        elif cached == 0:
            status = "cold"
        elif end is not None and cached <= row["template_prefix_tokens"]:
            status = "template_only"
        elif prime is not None and (separate_salts or row["system_sha256"] != rows[prime]["system_sha256"]):
            status = "nonshared"
        elif end is None:
            status = "unavailable"
        elif cached < end:
            status = "partial_system"
        else:
            status = "full_system"
        counts[status] += 1
    followers = sum(counts.values())
    return {"prime_lane": prime, "follower_selection": selection, "followers": followers, "counts": counts,
            "full_system_fraction": (counts["full_system"] / followers if followers and not counts["unavailable"]
                                     else None)}


def measure(pool, case, sizes, rep, salt, model, *, separate_salts=False, temperature=0.0, gateway_url=None):
    epoch = 0.0
    release = Future() if case.staged else None

    def set_epoch():
        nonlocal epoch
        epoch = time.perf_counter()

    gate = threading.Barrier(len(case.jobs) + 1, action=set_epoch)
    markers = {job.marker for job in case.jobs}

    def one(lane, job, body):
        offset = lane * case.stagger_s
        gate.wait()
        if release is not None and lane and not release.result():
            raise client.ApiError("lead request did not produce any content")
        delay = epoch + offset - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        start = time.perf_counter()
        ttft = None
        if case.stream:
            if release is not None and lane == 0:
                try:
                    answer, raw_usage, first = stream_answer(body, on_first=lambda: release.set_result(True))
                finally:
                    if not release.done():
                        release.set_result(False)
            else:
                answer, raw_usage, first = stream_answer(body, url=gateway_url)
            end = time.perf_counter()
            ttft = None if first is None else first - start
            answers = [answer]
        else:
            raw = server_call(client.post_json, CHAT, body, TIMEOUT_S)
            end = time.perf_counter()
            answers = parse_choices(raw, case.choices)
            raw_usage = raw.get("usage")
        usage = exact_usage(raw_usage)
        if separate_salts and usage["cached_tokens"] != 0:
            raise client.ApiError("isolated requests require zero reused tokens and exact cache counts")
        size = sizes[id(job.messages)]
        if usage["prompt_tokens"] != size["tokenize_prompt_tokens"]:
            raise client.ApiError("completion prompt usage disagrees with /tokenize")
        if not 1 <= usage["completion_tokens"] <= MAX_TOKENS * case.choices:
            raise client.ApiError("completion token usage is zero or exceeds the requested budget")
        return {"lane": lane, "sampling_seed": job.seed, **size, "scheduled_offset_s": offset,
                "dispatch_offset_s": start - epoch, "wall_s": end - start,
                "ttft_s": ttft, "ready_to_first_s": first - epoch if ttft is not None else None,
                "usage": usage, "choices": [grade(answer, job.marker, markers) for answer in answers]}

    settings = {"model": model, "max_tokens": MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
                "temperature": temperature, "n": case.choices}
    if case.stream:
        settings.update(stream=True, stream_options={"include_usage": True})
    bodies = [dict(settings, messages=job.messages, seed=job.seed,
                   cache_salt=f"{salt}-{lane}" if separate_salts else salt)
              for lane, job in enumerate(case.jobs)]
    futures = [pool.submit(one, lane, job, body) for lane, (job, body) in enumerate(zip(case.jobs, bodies))]
    gate.wait()
    rows = []
    for lane, future in enumerate(futures):
        try:
            rows.append(future.result())
        except client.ApiError as exc:
            raise client.ApiError(f"rep {rep}, {case.label}, request {lane}: {exc}") from None
    started = min(row["dispatch_offset_s"] for row in rows)
    last = max(row["dispatch_offset_s"] + row["wall_s"] for row in rows)
    first = min((row["dispatch_offset_s"] + row["ttft_s"] for row in rows if row["ttft_s"] is not None), default=None)
    wall = last - started
    tokens = {k: sum(row["usage"][k] for row in rows) if all(row["usage"][k] is not None for row in rows) else None
              for k in rows[0]["usage"]}
    return {"label": case.label, "rep": rep, "cache_salt_sha256": digest(salt), "stream": case.stream,
            "choices_per_request": case.choices, "stagger_s": case.stagger_s, "wall_s": wall,
            "first_content_s": None if first is None else first - started, "usage": tokens,
            "completion_tokens_per_s": tokens["completion_tokens"] / wall, "requests": rows,
            "cache_coverage": _cache_coverage(rows, separate_salts=separate_salts,
                                              ordered=case.staged or case.stagger_s > 0)}


def distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    return {"n": len(values), "min": values[0], "p50": statistics.median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1], "max": values[-1]}


def summarize(bursts):
    summaries = {}
    for label in dict.fromkeys(burst["label"] for burst in bursts):
        selected = [burst for burst in bursts if burst["label"] == label]
        rows = [row for burst in selected for row in burst["requests"]]
        choices = [choice for row in rows for choice in row["choices"]]
        coverage = [b["cache_coverage"] for b in selected if b.get("cache_coverage") is not None]
        summaries[label] = {
            "bursts": len(selected), "requests": len(rows), "choices": len(choices),
            "correct": sum(choice["correct"] for choice in choices),
            "cross_talk": sum(choice["cross_talk"] for choice in choices),
            "missing_cache_counts": sum(row["usage"]["cached_tokens"] is None for row in rows),
            "burst_wall_s": distribution(b["wall_s"] for b in selected),
            "first_content_s": distribution(b["first_content_s"] for b in selected),
            "request_wall_s": distribution(r["wall_s"] for r in rows),
            "ttft_s": distribution(r["ttft_s"] for r in rows),
            "ready_to_first_s": distribution(r["ready_to_first_s"] for r in rows),
            "completion_tokens_per_s": distribution(b["completion_tokens_per_s"] for b in selected),
            "cached_tokens_per_request": distribution(r["usage"]["cached_tokens"] for r in rows),
            "full_system_followers_per_burst": distribution(w["counts"]["full_system"] for w in coverage
                                                            if not w["counts"]["unavailable"]),
            "full_system_follower_fraction": distribution(w["full_system_fraction"] for w in coverage),
            "prompt_tokens_per_request": distribution(r["usage"]["prompt_tokens"] for r in rows),
            "completion_tokens_per_burst": distribution(b["usage"]["completion_tokens"] for b in selected),
            "server_counter_deltas": {k: distribution(b.get("server_counter_deltas", {}).get(k) for b in selected)
                                      for k in WORK_COUNTERS},
        }
    return summaries


def calibrate():
    """Exercise small and large graphs in private namespaces, not the measured prompts."""
    start = time.perf_counter()
    tokens = []
    for i, size in enumerate((76, 384, 742, 1490, 2380, 3640, 4480, 4920, 5504, 6520, 7930)):
        text = f"Calibration {i}. " + " example" * size + " Answer OK."
        messages = [{"role": "user", "content": text}]
        if i % 2:
            messages.extend([{"role": "assistant", "content": "OK."},
                             {"role": "user", "content": "Repeat your reply."}])
        reply = server_call(client.chat, messages, temperature=0.7, max_tokens=3, seed=i,
                            cache_salt=secrets.token_hex(16), timeout=TIMEOUT_S)
        if not reply.prompt_tokens or reply.cached_tokens != 0:
            raise client.ApiError("calibration requires cold prompts with exact cache accounting")
        tokens.append(reply.prompt_tokens)
    return {"prompt_tokens": tokens, "wall_s": time.perf_counter() - start}


@contextmanager
def gateway_pair(threshold):
    """Two private, otherwise identical relays. Health, tokenization and diagnostics stay native."""
    from media_gateway import GatewayServer
    from prefix_stage import PrefixStages

    class ObservedStages(PrefixStages):
        # The private benchmark relay handles each connection on its own thread.
        # Record only request seeds, never prompt or response data.
        def __init__(self, min_chars, wait_s):
            super().__init__(min_chars, wait_s)
            self.request = threading.local()
            self.follower_seeds = set()
            self.receipt_lock = threading.Lock()

        def key(self, body, auth, upstream):
            self.request.seed = body.get("seed")
            return super().key(body, auth, upstream)

        def arrive(self, key):
            wave, leader = super().arrive(key)
            if not leader:
                with self.receipt_lock:
                    self.follower_seeds.add(self.request.seed)
            return wave, leader

        def take_followers(self):
            with self.receipt_lock:
                followers, self.follower_seeds = self.follower_seeds, set()
                return followers

    endpoint = urlsplit(client.endpoint())
    if endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1':
        raise client.ApiError('gateway comparison needs the native http://127.0.0.1:PORT endpoint')
    with ExitStack() as stack:
        relays = {}
        for label, size in (('gateway_parallel', 0), ('gateway_staged', threshold)):
            try:
                server = stack.enter_context(GatewayServer(0, endpoint.port or 80, text_only=True,
                                                           stage_prefix_chars=size))
            except (OSError, ValueError):
                raise client.ApiError('cannot configure the private loopback gateways') from None
            if server._prefix_stages is not None:
                stages = server._prefix_stages
                server._prefix_stages = ObservedStages(stages.min_chars, stages.wait_s)
            worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05})
            worker.start()
            stack.callback(worker.join)
            stack.callback(server.shutdown)
            relays[label] = server
        yield relays


def check_staging(counts, clients, *, isolated):
    """Reject a parallel-vs-parallel result labelled as automatic staging."""
    if counts["leaders"] + counts["followers"] != clients:
        raise client.ApiError("not all requests qualified for gateway staging")
    if counts["wait_timeouts"]:
        raise client.ApiError("a gateway stage reached its wait deadline")
    if isolated and counts["followers"]:
        raise client.ApiError("gateway staged unrelated requests")
    if not isolated and not counts["followers"]:
        raise client.ApiError("no matching requests overlapped at the gateway")


def collect(args, model, bursts):
    rng = random.Random(args.seed)
    # No target or distractor can also be another lane's code, even in a later wave.
    codes = iter(rng.sample(range(100000000, 1000000000), 2 * args.clients * args.reps))
    namespace = secrets.token_hex(16)
    order = list(range({"short": 1, "choices": 2, "shared": 3, "staged": 2, "gateway": 2}[args.mode]))
    random.Random(args.seed).shuffle(order)
    with ExitStack() as stack:
        relays = stack.enter_context(gateway_pair(args.stage_prefix_chars)) if args.mode == "gateway" else {}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.clients))
        for rep in range(1, args.reps + 1):
            rep_seed = rng.getrandbits(63)
            rep_rng = random.Random(rep_seed)
            entries = [(f"{rep}-{lane} ({rep_rng.getrandbits(32):08x})", str(next(codes)), str(next(codes)))
                       for lane in range(args.clients)]
            cases = cases_for(args.mode, rep_rng, entries, prefix_size=args.prefix_size, unrelated=args.unrelated)
            if args.mode == "gateway" and any(len(j.messages[0]["content"]) < args.stage_prefix_chars
                                              for j in cases[0].jobs):
                raise client.ApiError("system message shorter than --stage-prefix-chars; lower the threshold")
            # Rotate the initial order to balance positions over consecutive repetitions.
            k = (rep - 1) % len(order)
            sizes = size_jobs(args.mode, cases, model, prefix_size=args.prefix_size)
            for i in order[k:] + order[:k]:
                case = cases[i]
                before = require_idle()
                salt = f"prefill-{namespace}-{rep}-{case.label}"
                relay = relays.get(case.label)
                if relay:
                    counters = relay.prefix_stage_counts()
                row = measure(pool, case, sizes, rep, salt, model, separate_salts=args.separate_salts,
                              temperature=args.temperature,
                              gateway_url=f"http://127.0.0.1:{relay.server_address[1]}" if relay else None)
                row["workload_seed"] = rep_seed
                bursts.append(row)
                row["server_counter_deltas"] = metric_deltas(before, require_idle(previous_burst=True))
                if relay:
                    counts = {k: v - counters[k] for k, v in relay.prefix_stage_counts().items()}
                    row["gateway_counts"] = counts
                    if case.label == "gateway_staged":
                        check_staging(counts, args.clients, isolated=args.separate_salts or args.unrelated)
                        followers = relay._prefix_stages.take_followers()
                        if len(followers) != counts["followers"] or not followers <= {
                            request["sampling_seed"] for request in row["requests"]
                        }:
                            raise client.ApiError("could not attribute gateway follower cache use to measured requests")
                        row["cache_coverage"] = _cache_coverage(row["requests"], separate_salts=args.separate_salts,
                                                               gateway_followers=followers)


def main():
    parser = client.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--mode", required=True, choices=("choices", "shared", "short", "staged", "gateway"),
                        help="n choices, prefix overlap, short waves, client staging, or automatic gateway staging")
    parser.add_argument("--prefix-size", choices=STAGED_PREFIXES, default=None,
                        help="staged/gateway: approximate shared system-message size (default: 27k)")
    parser.add_argument("--separate-salts", action="store_true",
                        help="staged/gateway: isolate each request to test that reuse disappears")
    parser.add_argument("--stage-prefix-chars", type=int, help="gateway: minimum shared system characters (65536)")
    parser.add_argument("--unrelated", action="store_true", help="gateway: distinct system messages per request")
    parser.add_argument("--clients", type=int, default=4, help="parallel clients/choices (default: 4)")
    parser.add_argument("--reps", type=int, default=3, help="repetitions per case (default: 3)")
    parser.add_argument("--seed", type=int, default=14123, help="workload and ordering seed (default: 14123)")
    parser.add_argument("--allow-queue", action="store_true",
                        help="allow short bursts larger than the active lane count, including queueing in latency")
    parser.add_argument("--calibrate", action="store_true",
                        help="first measure 11 unrelated graph sizes; report this cost separately")
    parser.add_argument("--receipt", type=Path, required=True, help="JSON result path (parent must exist)")
    args = parser.parse_args()
    if args.mode not in ("staged", "gateway") and (args.prefix_size or args.separate_salts):
        parser.error("--prefix-size and --separate-salts require --mode staged or gateway")
    if args.mode != "gateway" and (args.unrelated or args.stage_prefix_chars is not None):
        parser.error("--unrelated and --stage-prefix-chars require --mode gateway")
    if args.mode == "gateway":
        if args.stage_prefix_chars is None:
            args.stage_prefix_chars = 65536
        if not 1 <= args.stage_prefix_chars <= 1 << 20 or args.clients > 8:
            parser.error("gateway requires 1–1048576 prefix characters and at most eight clients")
    args.prefix_size = args.prefix_size or "27k"
    args.temperature = 0.7 if args.mode in ("staged", "gateway") else 0.0
    if args.allow_queue and args.mode != "short":
        parser.error("--allow-queue requires --mode short")
    if not 2 <= args.clients <= 64 or not 1 <= args.reps <= 100 or not 0 <= args.seed < 2**63:
        parser.error("require 2–64 clients, 1–100 repetitions, and a nonnegative 63-bit seed")
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error("use a dedicated loopback Flare endpoint")
    if not args.receipt.parent.is_dir():
        parser.error("receipt parent directory does not exist")
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error("choose a new receipt path")
    limitations = dict(LIMITATIONS)
    if args.mode == "choices":
        limitations["choices"] = ("Buffered in both arms; no TTFT. Hyperflare counts the prompt once and "
                                 "reports only the first choice's cache hit for n>1, while completion usage "
                                 "is summed. API prompt/cache totals are not comparable measures of GPU work.")
    receipt = {"schema": "bench-prefill-v1", "started_utc": datetime.now(timezone.utc).isoformat(),
               "mode": args.mode, "clients": args.clients, "reps": args.reps, "seed": args.seed,
               "settings": {"max_tokens": MAX_TOKENS, "thinking": False, "temperature": args.temperature, "timeout_s": TIMEOUT_S},
               "limitations": limitations, "bursts": []}
    if args.mode in ("staged", "gateway"):
        receipt["settings"].update(prefix_size=args.prefix_size, separate_salts=args.separate_salts)
    if args.mode == "gateway":
        receipt["settings"].update(stage_prefix_chars=args.stage_prefix_chars, unrelated=args.unrelated)
        limitations["staging"] = ("Both arms dispatch simultaneously to an eight-slot text-only loopback gateway. "
                                  "Only gateway_staged can wait. Inspect gateway_counts, cache use and elapsed time.")
    if args.mode == "staged":
        limitations["staging"] = ("All questions are ready together. The staged arm sends one real question first. "
                                  "ready_to_first_s includes the wait; ttft_s measures from HTTP dispatch. "
                                  "A first content delta does not guarantee a reusable checkpoint.")
    error = None
    try:
        model, lanes = preflight(args.clients, allow_queue=args.allow_queue)
        receipt["server"] = {"model": client._one_line(model), "advertised_max_concurrency": lanes}
        receipt["sampling_summary"] = client.sampling_summary(receipt["settings"],
                                                               metadata=client.model_sampling(model, lookup=True))
        if args.clients > lanes:
            print(f"Queued burst: {args.clients} clients, {lanes} advertised lanes")
        if args.calibrate:
            costs = receipt["calibration"] = calibrate()
            print(f"Calibration: {sum(costs['prompt_tokens']):,} uncached tokens, {costs['wall_s']:.3f}s "
                  "(not included in burst timings)", flush=True)
            require_idle(previous_burst=True)
        collect(args, model, receipt["bursts"])
    except client.ApiError as exc:
        error = str(exc)
        receipt["error"] = error
    receipt["summary"] = summarize(receipt["bursts"])
    correct = all(s["correct"] == s["choices"] for s in receipt["summary"].values())
    code, verdict = ((client.CANNOT_RUN, "CANNOT_RUN") if error else
                     (client.PASS, "PASS") if correct else (client.FAIL, "FAIL"))
    receipt["verdict"] = verdict
    write_receipt(args.receipt, receipt)
    for label, row in receipt["summary"].items():
        if args.mode in ("staged", "gateway"):
            first = row["ready_to_first_s"]
            latency = "" if first is None else f"; median first content including wait {first['p50']:.3f}s"
        else:
            ttft = row["ttft_s"]
            latency = "" if ttft is None else f"; median TTFT {ttft['p50']:.3f}s"
        coverage = row["full_system_follower_fraction"]
        cache = "" if coverage is None else f"; median followers with full system {coverage['p50']:.0%}"
        print(f"{label}: median burst wall {row['burst_wall_s']['p50']:.3f}s{latency}; "
              f"{row['completion_tokens_per_s']['p50']:.2f} aggregate tok/s; "
              f"correct {row['correct']}/{row['choices']}; cross-talk {row['cross_talk']}{cache}")
    print(f"{verdict}" + (f": {error}" if error else ""))
    return code


if __name__ == "__main__":
    client.run(main)
