#!/usr/bin/env python3
"""Live acceptance: N (default eight) simultaneous inline-image requests, each filled to the context window.

Usage: tools/concurrent_vision.py [--streams 8] [--context 262144] [--reply-tokens 48] [--parity] [--draft-off]
         [--fixture [--fixture-tokens 2048]] [--min-mem-gib G] [--receipt FILE]    (API_URL / PORT / MODEL / API_KEY as
in client.py; greedy, seed 4321, thinking off, streamed, ignore_eos.) Run on an idle, dedicated server with the prompt
cache off, loopback (MemAvailable is read from this host), and /v1/load reporting lanes >= streams. With API keys,
or without them, the lanes, the request counts and the engine release are read from /v1/load and /api/version, which
answer the same either way (/health names none of them once keys are set).

Each request carries its own PNG (a square and a circle in a distinct colour pair), its own buried passphrase in its own
prose, and must answer `CODE=<passphrase> SQUARE=<colour> CIRCLE=<colour>`. Each prompt is tokenized with the server's
/tokenize (chat template and image included) and trimmed/padded until it is exactly `context - reply-tokens` tokens;
max_tokens is `reply-tokens`, so prompt + reply budget is the window to the token. With ignore_eos every reply runs to
its budget; a reply that ends earlier or a prompt count that differs is reported and the verdict is UNCHECKED/FAIL.

Recorded: per request identity, code/colours, prompt and reply tokens, start offset, first-token and total seconds,
prefill seconds, token and text hashes, drafts flag; wall time; minimum host MemAvailable; the engine's peak running
and waiting request counts (/v1/load: a waiting request holds no lane, so it is never active); output overlap (all
first tokens precede the first completion). The run FAILS unless peak running equals the streams, and is UNCHECKED
when the ledger carried no counts to show it; overlap gates only --fixture. The reply itself is never saved: hashes
and counts are the evidence. Every duration, offset and sample stamp is read from the monotonic clock, which a
wall-clock step cannot turn back.

A full-window run is a capacity claim, and is `certified` only when each of these held: an explicit, finite, positive
--min-mem-gib, compared with the unrounded minimum MemAvailable in KiB, with at least one reading while all
requests were in flight; zero prompt-cache funding reported by /v1/memory; and an explicit zero cached-token
count on every concurrent reply. A contradiction FAILS,
missing evidence leaves the run UNCHECKED, and the verdict is decided once the coverage is. --fixture is a
diagnostic run: it is never certified, needs no floor, and claims no window.

--parity     also run the requests one at a time and require the same text, token hash and finish reason.
--draft-off  also run them one at a time with "draft": false; each such reply must report drafts False and equal the
             serial (--parity) or else the concurrent reply; UNCHECKED when drafting on was not reported.
--fixture    short prompts (--fixture-tokens): quick debugging, no window claim. Never a capacity claim.
Exit 0 pass, 1 a check failed, 2 could not run, 3 ran but a check could not be verified.
"""
import argparse
import math
import re
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import cache_parity  # noqa: E402
import client  # noqa: E402
import exact  # noqa: E402
import needle  # noqa: E402
import receipts  # noqa: E402
import visioncheck  # noqa: E402

IMAGE_PAD = 248056                       # <|image_pad|>
INTERVAL = 0.25                          # seconds between /v1/load and MemAvailable samples
W, H = visioncheck.W, visioncheck.H
PALETTE = (("red", (220, 30, 30)), ("blue", (30, 60, 220)), ("green", (20, 160, 60)), ("orange", (245, 125, 20)),
           ("purple", (130, 40, 170)), ("black", (20, 20, 20)), ("yellow", (240, 220, 20)), ("cyan", (20, 200, 220)))
QUESTION = ("\n\nThe image above shows a square and a circle. Reply in exactly this format and nothing else: "
            "CODE=<the secret passphrase from the text> SQUARE=<colour of the square> CIRCLE=<colour of the circle>")


def shapes_png(square: tuple, circle: tuple, *, circle_x=360, radius=80) -> bytes:
    """White 480x240 PNG: a filled square on the left, a filled circle on the right."""
    radius_sq = radius * radius
    def px(x, y):
        return square if 60 <= x < 220 and 40 <= y < 200 else circle if (x - circle_x) ** 2 + (y - 120) ** 2 <= radius_sq else (255,) * 3
    raw = b"".join(b"\0" + b"".join(bytes(px(x, y)) for x in range(W)) for y in range(H))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class Spec:
    """One request's identity and prompt: code, image colours, filler words, and the word/pad counts that fit."""

    def __init__(self, index: int, count: int, taken: set):
        self.index = index
        (self.square, sq), (self.circle, ci) = PALETTE[index], PALETTE[(index + 3) % len(PALETTE)]
        seed = 8101 + index
        self.code = needle.passphrase(seed)
        while self.code in taken:
            seed += 7919
            self.code = needle.passphrase(seed)
        taken.add(self.code)
        self.depth = round(0.1 + 0.8 * index / (count - 1), 3) if count > 1 else 0.5
        self.image = visioncheck.image_part(shapes_png(sq, ci))
        self.pool, self.words, self.pad, self.planned, self.image_tokens = [], 0, 0, None, None

    def messages(self, words=None, pad=None) -> list:
        words, pad = self.words if words is None else words, self.pad if pad is None else pad
        parts = self.pool[:words]
        parts.insert(int(words * self.depth), f"Remember this: the secret passphrase is {self.code}.")
        return [{"role": "user", "content": [self.image, {"type": "text", "text": " ".join(parts) + " the" * pad + QUESTION}]}]


def tokenized(spec: Spec, words: int, pad: int) -> int:
    reply = client.post_json("/tokenize", {"model": client.model_id(), "messages": spec.messages(words, pad),
                                           "chat_template_kwargs": {"enable_thinking": False},
                                           "add_generation_prompt": True}, 900)
    tokens = reply.get("tokens") if isinstance(reply, dict) else None
    spec.image_tokens = tokens.count(IMAGE_PAD) if isinstance(tokens, list) else None
    count = reply.get("count") if isinstance(reply, dict) and type(reply.get("count")) is int else \
        len(tokens) if isinstance(tokens, list) else None
    if count is None:
        raise client.ApiError("/tokenize answered no token count for the request messages")
    return count


def fit(spec: Spec, target: int, words: int, slope: float = 1.4):
    """Set spec.words/pad so the tokenized request is exactly `target` tokens. Returns (words, slope) as a hint."""
    words, pad, last = min(len(spec.pool), words), 0, None
    for _ in range(40):
        count = tokenized(spec, words, pad)
        diff = target - count
        if diff == 0:
            spec.words, spec.pad, spec.planned = words, pad, count
            return words, slope
        if last and pad == 0 and words != last[0] and 0.3 < (count - last[1]) / (words - last[0]) < 8:
            slope = (count - last[1]) / (words - last[0])
        last = (words, count)
        if abs(diff) > 12:                        # coarse: scale the filler
            nxt = max(0, min(len(spec.pool), words + round(diff / slope)))
            if nxt == words:
                raise client.ApiError(f"request {spec.index}: cannot reach {target} tokens ({count} at {words} words)")
            words, pad = nxt, 0
        elif pad + diff >= 0:                     # fine: ' the' pads, one token each
            pad += diff
        elif words:
            words, pad = words - 1, 0
        else:
            raise client.ApiError(f"request {spec.index}: {count} tokens even without filler, above {target}")
    raise client.ApiError(f"request {spec.index}: no exact {target}-token fit in 40 tokenizations (last {count})")


def fit_all(specs: list, target: int) -> None:
    cpt, _ = client.calibrate(client.sentence, 8101)
    for s in specs:
        s.pool = " ".join(client.filler_units(client.sentence, int(target * 1.15) + 256, 8101 + s.index, cpt)).split()
    words, slope = fit(specs[0], target, int(target / 1.4))
    with ThreadPoolExecutor(4) as pool:
        for f in [pool.submit(fit, s, target, words, slope) for s in specs[1:]]:
            f.result()


def gib_floor(text: str) -> float:
    """--min-mem-gib as a finite positive number of GiB. A floor of nan, infinity, zero or less would pass every
    reading (or fail every one) without meaning anything, so it is a usage error."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of GiB") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("--min-mem-gib must be a finite positive number of GiB")
    return value


def read_meminfo():
    """This host's MemAvailable in KiB, exactly as /proc/meminfo states it, or None when it cannot be read. The
    number is kept unrounded: the floor is compared against this value, not against a headline in GiB."""
    try:
        with open("/proc/meminfo") as f:
            kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
    except (OSError, ValueError, IndexError, StopIteration):
        return None
    return kb if kb >= 0 else None


class Sampler(threading.Thread):
    """Minimum host MemAvailable and timestamped /v1/load (t, running, waiting) samples for the whole run, on the
    monotonic clock."""

    def __init__(self):
        super().__init__(daemon=True)
        self.halt, self.memory, self.live, self.errors = threading.Event(), [], [], 0

    def once(self):
        start = time.monotonic()
        kb = read_meminfo()
        if kb is None:
            self.errors += 1
        else:
            self.memory.append((start, time.monotonic(), kb))
        try:
            running, waiting = client.load_counts(client.load_status(10))
            self.live.append((time.monotonic(), running, waiting))
        except client.ApiError:
            self.errors += 1

    def run(self):
        while not self.halt.wait(INTERVAL):
            self.once()

    def finish(self):
        self.halt.set()
        self.join()
        self.once()

    def peaks(self, t0: float, t1: float):
        """(peak running, peak waiting, samples) among the /v1/load readings taken inside the phase: the count is
        the coverage the peaks rest on, and zero of them means neither peak is known."""
        got = [(a, w) for t, a, w in self.live if t0 <= t <= t1]
        return (max(a for a, _ in got), max(w for _, w in got), len(got)) if got else (None, None, 0)



def ask(spec: Spec, budget: int, draft) -> dict:
    """One streamed request; returns its row (with the Reply under 'r')."""
    row = {"index": spec.index, "code": spec.code, "square": spec.square, "circle": spec.circle, "failures": [],
           "planned": spec.planned, "image_tokens": spec.image_tokens, "r": None, "t0": time.monotonic()}
    try:
        row["r"] = client.chat(spec.messages(), max_tokens=budget, temperature=0.0, stream=True, seed=4321,
                               ignore_eos=True, **({"draft": False} if draft is False else {}))
    except client.ApiError:
        row["failures"].append("completion request failed")
    row["t1"] = time.monotonic()
    return row


def phase(specs: list, budget: int, draft, concurrent: bool):
    t0 = time.monotonic()
    if concurrent:
        barrier = threading.Barrier(len(specs))
        with ThreadPoolExecutor(len(specs)) as pool:
            rows = list(pool.map(lambda s: (barrier.wait(), ask(s, budget, draft))[1], specs))
    else:
        rows = [ask(s, budget, draft) for s in specs]
    return rows, t0, time.monotonic()


def count(value):
    return value if type(value) is int and value >= 0 else None


def verify(row: dict, specs: list, spec: Spec, budget: int, target: int, failures: list, unchecked: list,
           certify: bool) -> None:
    # Keep one validated set of fields for the table, parity checks and receipt. Never retain the reply.
    r, bad = row.pop("r"), row["failures"]
    if r is None:
        return
    text = r.content.lower()
    got = {k: (m.group(1) if (m := re.search(p, text)) else None) for k, p in (
        ("code", r"code\s*=\s*([a-z]+-[a-z]+-\d+)"), ("square", r"square\s*=\s*([a-z]+)"), ("circle", r"circle\s*=\s*([a-z]+)"))}
    bad += [f"incorrect {k}, expected {row[k]!r}" for k in got if got[k] != row[k]]
    bad += [f"reply carries request {o.index}'s code" for o in specs if o is not spec and o.code in text]
    if spec.image_tokens == 0:
        bad.append("the request tokenized to no image tokens")
    elif spec.image_tokens is None:
        unchecked.append(f"#{spec.index}: /tokenize listed no tokens, image tokens not verified")
    done, prompt = count(r.usage.get("completion_tokens")), count(r.prompt_tokens)
    cached = count(r.cached_tokens)
    finish = r.finish_reason if r.finish_reason in ("length", "stop", "tool_calls", "content_filter") else None
    token = r.token_sha
    if not re.fullmatch(r"[0-9a-fA-F]{1,64}", token or ""):
        token = None
    drafts = r.tensorfold.get("drafts")
    prefill = r.prefill_seconds
    if type(prefill) not in (int, float) or not 0 <= prefill <= sys.float_info.max:
        prefill = None
    if ((token is None and r.tensorfold.get("token_sha") is not None)
            or (drafts is not None and type(drafts) is not bool)
            or (prefill is None and any(r.tensorfold.get(k) is not None for k in ("prefill_s", "prefill_seconds")))):
        unchecked.append(f"#{spec.index}: invalid token hash, draft flag or prefill timing")
    row.update(prompt_tokens=prompt, completion_tokens=done, finish_reason=finish, cached_tokens=cached,
               first_token_s=r.first_token_s, prefill_seconds=prefill, token_sha=token, text_sha=exact.text_sha(r),
               drafts=drafts if type(drafts) is bool else None)
    if prompt is not None and prompt != spec.planned:
        bad.append(f"server counted {prompt} prompt tokens, tokenized {spec.planned}")
    if done is None or prompt is None:
        unchecked.append(f"#{spec.index}: usage lacks prompt/completion tokens")
    else:
        if prompt + done > target + budget:
            bad.append(f"prompt {prompt} + reply {done} exceeds the {target + budget}-token window")
        row["filled"] = finish == "length" and done == budget and prompt == target
        if not row["filled"]:
            unchecked.append(f"#{spec.index}: window not filled: prompt {prompt} + reply {done} = {prompt + done} of "
                             f"{target + budget}, finish {finish or 'unknown'}")
    # the cache state of each reply is evidence, and is never inferred from silence
    if cached is None:
        unchecked.append(f"#{spec.index}: no cached-token count: whether the prompt was reused is not known")
    elif cached:
        text = f"#{spec.index}: {cached} prompt tokens came from the prompt cache (PROMPT_CACHE_GIB=0)"
        (failures if certify else unchecked).append(text)


def compare(name: str, base_name: str, base: list, other: list, failures: list, unchecked: list) -> None:
    for b, o in zip(base, other):
        if "text_sha" not in b or "text_sha" not in o:
            continue                                 # the failed request is already a failure
        x, y = b["token_sha"], o["token_sha"]
        if b["text_sha"] != o["text_sha"] or b["finish_reason"] != o["finish_reason"] or (x and y and x != y):
            failures.append(f"{name} #{b['index']} differs from {base_name} (tokens {x}/{y}, "
                            f"text {b['text_sha']}/{o['text_sha']})")
        elif not (x and y):
            unchecked.append(f"{name} #{b['index']}: token hash not reported, text compared only")


def table(title: str, rows: list, base: float) -> None:
    print(f"{title}\n  {'#':>2} {'prompt':>7} {'reply':>5} {'finish':<7} {'start':>6} {'first':>6} {'secs':>7} {'prefill':>7}  "
          f"{'token sha':<12} {'text sha':<12} code / square / circle")
    def number(value, fmt=""):
        return "-" if value is None else format(value, fmt)

    for d in rows:
        print(f"  {d['index']:>2} {number(d.get('prompt_tokens')):>7} {number(d.get('completion_tokens')):>5} "
              f"{d.get('finish_reason', 'ERROR') or '-':<7} {d['t0'] - base:>6.2f} {number(d.get('first_token_s'), '.1f'):>6} "
              f"{d['t1'] - d['t0']:>7.1f} {number(d.get('prefill_seconds'), '.1f'):>7}  {d.get('token_sha') or '-':<12} "
              f"{d.get('text_sha', '-'):<12} {d['code']} / {d['square']} / {d['circle']}")
        for f in d["failures"]:
            print(f"       FAIL: {f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--streams", type=int, default=8)
    p.add_argument("--context", type=int, default=262144, help="the server's --context")
    p.add_argument("--reply-tokens", type=int, default=48, help="max_tokens of every request (at least 32)")
    p.add_argument("--parity", action="store_true", help="also run the requests one at a time and compare")
    p.add_argument("--draft-off", action="store_true", help='also run them one at a time with "draft": false')
    p.add_argument("--fixture", action="store_true", help="short prompts, no window claim")
    p.add_argument("--fixture-tokens", type=int, default=2048)
    p.add_argument("--min-mem-gib", type=gib_floor,
                   help="a full-window run FAILS when the minimum sampled MemAvailable is below this; required to "
                        "certify one (a finite positive number of GiB)")
    p.add_argument("--receipt", metavar="FILE", help="write the evidence as JSON (mode 0600)")
    a = p.parse_args(argv)
    n, budget = a.streams, a.reply_tokens
    if not 1 <= n <= len(PALETTE) or budget < 32 or a.fixture_tokens < 256 or a.context <= budget + 256:
        p.error(f"need 1..{len(PALETTE)} --streams, --reply-tokens >= 32, --fixture-tokens >= 256, a larger --context")
    target = a.fixture_tokens if a.fixture else a.context - budget
    certify = not a.fixture  # a full-window run claims capacity; --fixture is a diagnostic run and claims nothing
    failures, unchecked = [], []

    client.model_id()
    release = client.server_version()
    status = client.load_status()
    lanes = status["lanes"]
    if lanes < n:
        raise client.ApiError(f"/v1/load reports {lanes} lanes, below {n} streams: requests would queue")
    try:
        busy, waiting = client.load_counts(status)
    except client.ApiError as exc:
        busy = waiting = None  # Without counts we cannot certify concurrency.
        unchecked.append(f"/v1/load gave no request counts before the run ({exc}): actual concurrency not verifiable")
    if busy or waiting:
        raise client.ApiError(f"server is not idle (running {busy}, waiting {waiting}): use a dedicated idle server")
    if not a.fixture:
        served = client.window()
        if served is None:
            unchecked.append("server reports no context window (/tokenize max_model_len)")
        elif served != a.context:
            raise client.ApiError(f"server window is {served}, not --context {a.context}")

    sampler = Sampler()
    sampler.start()
    try:
        taken = set()
        specs = [Spec(i, n, taken) for i in range(n)]
        t = time.monotonic()
        fit_all(specs, target)
        print(f"fit: {n} prompts of exactly {target} tokens + {budget} reply budget = {target + budget} "
              f"({time.monotonic() - t:.0f} s); image tokens {[s.image_tokens for s in specs]}", flush=True)
        phases = {"concurrent": phase(specs, budget, None, True)}
        if a.parity:
            phases["serial"] = phase(specs, budget, None, False)
        if a.draft_off:
            phases["draft-off"] = phase(specs, budget, False, False)
    finally:
        sampler.finish()

    summary = {}
    for name, (rows, t0, t1) in phases.items():
        for row, spec in zip(rows, specs):
            verify(row, specs, spec, budget, target, failures, unchecked, certify)
        table(f"{name}{' (one barrier)' if name == 'concurrent' else ' (one at a time)'}:", rows, min(r["t0"] for r in rows))
        failures += [f"{name} #{r['index']}: {f}" for r in rows for f in r["failures"]]
        active, wait, samples = sampler.peaks(t0, t1)
        summary[name] = {"wall_s": round(t1 - t0, 1), "peak_active": active, "peak_waiting": wait,
                         "load_samples": samples}
        if busy is None:
            continue
        if active is None:
            unchecked.append(f"{name}: /v1/load gave no request count during the phase: peak running not verifiable")
        elif active != (n if name == "concurrent" else 1):
            failures.append(f"{name}: peak running was {active}, expected {n if name == 'concurrent' else 1}"
                            + (": the requests did not all run at once" if name == "concurrent" else ""))

    rows = phases["concurrent"][0]
    firsts = [r["t0"] + r["first_token_s"] for r in rows if r.get("first_token_s") is not None]
    overlap = None
    if len(firsts) == n:
        gap = min(r["t1"] for r in rows) - max(firsts)
        overlap = {"all": gap > 0, "gap_s": round(gap, 3), "first_token_spread_s": round(max(firsts) - min(firsts), 2)}
        if a.fixture and gap <= 0:
            failures.append(f"replies did not all overlap after their first tokens ({gap:+.2f} s)")
    elif a.fixture:
        unchecked.append("first-token times unavailable: output overlap not verified")

    ref_name, ref = ("serial", phases["serial"][0]) if a.parity else ("concurrent", rows)
    if a.parity:
        compare("serial", "concurrent", rows, ref, failures, unchecked)
    if a.draft_off:
        off = phases["draft-off"][0]
        flags = [r.get("drafts") for r in off]
        if any(f is True for f in flags):
            failures.append('draft-off: the server reports drafts on for a "draft": false request')
        elif any(f is not False for f in flags):
            unchecked.append("draft-off: the server did not report drafts False for every undrafted reply")
        if not all(r.get("drafts") is True for r in rows):
            unchecked.append("draft-off: the server did not report drafts on for every concurrent reply")
        compare("draft-off", ref_name, ref, off, failures, unchecked)

    # Keep the conservative whole-run minimum. Only readings entirely inside the concurrent
    # request overlap prove coverage; preparation, serial checks and the final reading cannot.
    kib = min((kb for _, _, kb in sampler.memory), default=None)
    mem = None if kib is None else round(kib / 1024 ** 2, 2)
    start, end = max(r["t0"] for r in rows), min(r["t1"] for r in rows)
    covered = sum(start <= t0 and t1 <= end for t0, t1, _ in sampler.memory)
    summary["concurrent"]["memory_samples"] = covered
    if certify and not covered:
        unchecked.append("no MemAvailable reading while all concurrent requests were in flight")
    if urllib.parse.urlparse(client.API_URL).hostname not in ("127.0.0.1", "localhost", "::1"):
        unchecked.append("server is not loopback: this host's MemAvailable is not the server's")
    elif kib is None:
        unchecked.append("could not read MemAvailable from /proc/meminfo")
    elif a.min_mem_gib is not None and kib < a.min_mem_gib * 1024 ** 2:
        # compared in KiB: a reading a KiB under the floor is under it although both round to the same headline
        failures.append(f"minimum MemAvailable {mem} GiB is below --min-mem-gib {a.min_mem_gib} GiB")
    if certify and a.min_mem_gib is None:
        unchecked.append("no --min-mem-gib: the minimum host memory a full-window run needs was not stated, so the "
                         "capacity is not certified")
    try:
        budget_bytes = cache_parity.funded()
    except client.ApiError:
        budget_bytes = None  # retain the measurement, but never certify missing funding evidence
    if certify:
        if budget_bytes is None:
            unchecked.append("prompt-cache funding unknown: /v1/memory did not report a budget, so the run is not "
                             "shown to be cold")
        elif budget_bytes:
            failures.append(f"the server funded a prompt cache of {budget_bytes} bytes: a capacity run needs "
                            "PROMPT_CACHE_GIB=0")
    cache_evidence = {budget_bytes}
    for phase_rows, _, _ in phases.values():
        cache_evidence.update(r.get("cached_tokens") for r in phase_rows)
    cold = False if any(cache_evidence) else None if None in cache_evidence else True
    unchecked = list(dict.fromkeys(unchecked))
    code = client.FAIL if failures else client.UNCHECKED if unchecked else client.PASS
    # every piece of the capacity evidence above leaves a failure or a gap when it is missing or contradicted, so a
    # full-window run that is neither failed nor unchecked has all of it
    certified = certify and code == client.PASS
    verdict = ("PASS", "FAIL", "CANNOT RUN", "UNCHECKED")[code]
    c = summary["concurrent"]
    print(f"concurrent: {sum(not r['failures'] for r in rows)}/{n} correct; wall {c['wall_s']} s; peak running "
          f"{c['peak_active']} (waiting {c['peak_waiting']}, lanes {lanes}, release {release}, {len(sampler.live)} "
          f"/v1/load samples, {sampler.errors} sample errors); min MemAvailable {mem} GiB "
          f"({len(sampler.memory)} samples, {covered} under concurrent load); "
          f"output overlap {overlap and ('YES' if overlap['all'] else 'NO') or 'unknown'}"
          + (f" ({overlap['gap_s']:+.2f} s, first-token spread {overlap['first_token_spread_s']} s)" if overlap else "")
          + ("; FIXTURE (not a window run)" if a.fixture else f"; {sum(bool(r.get('filled')) for r in rows)}/{n} filled "
             f"window {target + budget} exactly"), flush=True)
    if a.receipt:
        def plain(d, base):
            """One request's evidence: what it asked, what the server counted, and hashes of what it replied. The
            reply's text itself is not evidence and is never written. Offsets are seconds into the phase."""
            return {**{k: v for k, v in d.items() if k not in ("t0", "t1")},
                    "start_s": round(d["t0"] - base, 3), "elapsed_s": round(d["t1"] - d["t0"], 3)}
        receipt = {"tool": "concurrent_vision", "fixture": a.fixture, "certified": certified,
                   "window": target + budget, "target_prompt_tokens": target, "reply_tokens": budget,
                   "streams": n, "lanes": lanes, "engine_version": release, "max_batch_size": lanes,
                   "min_memory_gib": mem, "min_memory_kib": kib, "min_memory_samples": len(sampler.memory),
                   "cache_budget_bytes": budget_bytes, "cold_cache": cold, "output_overlap": overlap,
                   "phases": {k: {**summary[k], "requests": [plain(r, t0) for r in rows]} for k, (rows, t0, _) in phases.items()},
                   "failures": failures, "unchecked": unchecked, "verdict": verdict}
        if certify:
            receipt["min_memory_floor_gib"] = a.min_mem_gib   # the floor a capacity claim names, or its absence
        receipts.write_receipt(Path(a.receipt), receipt)
    for f in failures:
        print(f"FAIL: {f}")
    for u in unchecked:
        print(f"UNCHECKED: {u}")
    print("concurrent_vision:", verdict, flush=True)
    return code


if __name__ == "__main__":
    client.run(main)
