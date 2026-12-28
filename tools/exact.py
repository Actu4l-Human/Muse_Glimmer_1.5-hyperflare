#!/usr/bin/env python3
"""Exactness at the API: replies must not depend on drafting or on what else runs at the same time.

Usage: tools/exact.py [--max-tokens 160] [--prompts N] [--pad TOKENS | --lengths 4096,8193] [--plain | --sampled]
                      [--require-overlap [--repeats 2] [--orders 3]]
       (API_URL / PORT / MODEL as in client.py; thinking off). --pad puts ~TOKENS of generated prose before each
       question, with different text per prompt, to exercise the prefill path. --lengths does the same for exact token
       counts, each question once per count with prose of its own, measured with the server's /tokenize.
Sends the same fixed-seed requests (greedy by default) three ways:
  serial   one at a time, drafts as the server serves them
  nodraft  one at a time with "draft": false
  conc     all at once (threads), drafts as served
and prints, per prompt, the sha256 of each reply's text (12 hex) and the server's token sha.
Checks: nodraft == serial and conc == serial (text, token sha, finish reason).
Each is a PASS only on the server's evidence for every reply: a token hash; the draft mode each way asked for (drafts
on for the serial and concurrent requests, off for the "draft": false controls); and an accepted draft among the serial
replies and among the concurrent ones. Evidence the server does not give is UNCHECKED, never a pass. A reply that
differs, a "draft": false request the server drafted anyway (it reports drafts on, or counts accepted drafts) and an
invalid accepted count are a FAIL whatever else is missing. A server that says it served without drafts leaves the
draft check UNCHECKED, since then it compared serial with serial.
Use --plain for a DRAFTS=0 server: compare serial and concurrent replies; a reply that reports drafting on or accepted
drafts fails the check, and one that does not report drafting off leaves it UNCHECKED.
The lane count in the PASS note is /v1/load's (the same with and without API keys): with one lane the concurrent
requests queued and the note says batching was not exercised; when it cannot be read the note says that instead.
Use --sampled for fixed-seed, temperature-0.8 parity within the same drafted profile. It requires sampled telemetry
and generated-token hashes for all replies as well.
--require-overlap is the strict form, for a dedicated loopback server that is idle and has its prompt cache off (it
refuses any other): the serial requests (and the "draft": false ones) are repeated (--repeats passes) and the
concurrent requests are sent in several groups that start in another order each time (--orders groups), every request
released by a barrier. Every reply must equal the first serial pass in text, token hash, finish reason, prompt and
completion token counts, report no cached prompt token, and report the sampling that was asked for ("greedy", or
"exact" for --sampled); a reply that contradicts that fails and one that does not report it is UNCHECKED. While each
group is open /v1/load is read (as qualification.py reads it): a group passes only when a reading inside it shows
min(prompts, lanes) requests running at once, more than the lane count is a FAIL, and fewer, none or an unreadable
ledger is UNCHECKED. That a reading shows requests holding lanes together is all it shows: it does not show that the
engine ran them in one CUDA batch. A reading that shows two requests running during a one-at-a-time pass is a FAIL.
Exit 0 pass, 1 a reply differs or a control was drafted, 2 could not run, 3 a check could not be verified.
"""
import argparse
import hashlib
import re
import sys
import threading
import time
from typing import NamedTuple
from urllib.parse import urlsplit

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import client  # noqa: E402

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Explain in four sentences why the sky looks blue during the day and red at sunset.",
    "List the first twelve prime numbers, then give their sum and show the addition.",
    "Translate into French: 'The old bridge was repaired before the winter storms came to the valley.'",
    "Write a short JSON object describing a library book with title, author, year and three subject tags.",
    "A train leaves at 09:40 and arrives at 13:15. How long is the trip? Show the steps.",
]

VERDICT = {client.PASS: "PASS", client.FAIL: "FAIL", client.UNCHECKED: "UNCHECKED"}
ORDER_STAGGER_S = 0.05   # strict: each request of a concurrent group starts this long after the one before it
IDLE_WAIT_S = 15         # strict: how long the server may take to show no request before the next one is sent
TAIL = "\n\n"


class Pass(NamedTuple):
    """One strict pass: a way (serial, nodraft, conc), its label in the output, the reply to each prompt, and the
    ledger batches its requests were open for (one a request, or one a concurrent group). `order` names the start
    order of a concurrent group."""
    way: str
    label: str
    replies: list
    batches: list
    order: str = ""


def text_sha(r: client.Reply) -> str:
    blob = r.content + "\x00" + r.reasoning + "\x00" + "".join(f"{c['name']}({c['arguments']})" for c in r.tool_calls)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def ask(prompt: str, max_tokens: int, **extra) -> client.Reply:
    return client.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, thinking=False,
                       **({"temperature": 0.0, "seed": 4321} | extra))


def same(a: client.Reply, b: client.Reply) -> bool:
    if text_sha(a) != text_sha(b) or a.finish_reason != b.finish_reason:
        return False
    if a.token_sha is not None and b.token_sha is not None and a.token_sha != b.token_sha:
        return False
    return True


def flag(r: client.Reply):
    """The draft mode the server reports for a reply: True on, False off, None when it does not say (or says it in
    another form than a boolean)."""
    d = r.tensorfold.get("drafts")
    return d if type(d) is bool else None


def accepted(r: client.Reply):
    """The drafted tokens the server says the reply accepted: a non-negative whole number, else None."""
    n = r.speculative.get("accepted")
    return n if type(n) is int and n >= 0 else None


def bad_accepted(r: client.Reply) -> bool:
    """The reply reports an accepted-draft count that is not a non-negative whole number."""
    return r.speculative.get("accepted") is not None and accepted(r) is None


def lane_note(lanes, plain: bool = False) -> str:
    """What /v1/load's lane count says about the concurrent requests."""
    if lanes == 1:
        return " (requests queued, batching not exercised)" if plain else " (server lanes 1: the requests queued, batching not exercised)"
    if lanes is not None:
        return f" (server lanes {lanes})"
    return " (server lane count unknown: whether the requests queued is not verified)"


def judge_draft(serial: list, nodraft: list, sampled: bool) -> tuple[int, str]:
    """(code, line) for the serial replies, drafted as the server serves them, against the same requests sent with
    "draft": false. A mismatch or a drafted control fails; missing evidence leaves the comparison unchecked."""
    on, off = [flag(s) for s in serial], [flag(n) for n in nodraft]
    counts = [accepted(s) for s in serial]
    if any(bad_accepted(r) for r in (*serial, *nodraft)):
        return client.FAIL, "invalid accepted draft count"
    if any(u is True for u in off) or any(accepted(n) for n in nodraft):
        return client.FAIL, 'the server reports drafts on for "draft": false requests'
    if not all(same(s, n) for s, n in zip(serial, nodraft)):
        return client.FAIL, 'a reply with drafts differs from the same request with "draft": false'
    if not all(d is True for d in on):
        why = ("the server reports it served without drafts" if any(d is False for d in on) else
               "the server does not report whether drafts ran")
    elif not all(u is False for u in off):
        why = 'the server does not report drafting off for the "draft": false replies'
    elif not all(r.token_sha for r in (*serial, *nodraft)):
        why = "a reply lacks a token hash"
    elif None in counts:
        why = "the server does not report how many drafts it accepted"
    elif not sum(counts):
        why = "the server accepted no draft, so the drafted path barely ran"
    elif sampled and any(r.tensorfold.get("sampling") != "exact" for r in (*serial, *nodraft)):
        why = "the server does not report exact fixed-seed sampling for every reply"
    else:
        return client.PASS, (f'{len(serial)} drafted replies ({sum(counts)} drafts accepted) equal the "draft": false '
                             "ones")
    return client.UNCHECKED, why


def judge_conc(serial: list, conc: list, sampled: bool, lanes) -> tuple[int, str]:
    """(code, line) for the replies sent all at once against the same requests sent one at a time."""
    on, counts = [flag(c) for c in conc], [accepted(c) for c in conc]
    if any(bad_accepted(c) for c in (*serial, *conc)):
        return client.FAIL, "invalid accepted draft count"
    if not all(same(s, c) for s, c in zip(serial, conc)):
        return client.FAIL, "a reply sent concurrently differs from the same request sent alone"
    if not all(flag(r) is True for r in serial):
        why = "drafting was not confirmed on the serial requests"
    elif not all(d is True for d in on):
        why = ("the server reports it served the concurrent requests without drafts" if any(d is False for d in on)
               else "the server does not report whether drafts ran in the concurrent replies")
    elif not all(r.token_sha for r in (*serial, *conc)):
        why = "a reply lacks a token hash"
    elif None in counts:
        why = "the server does not report how many drafts the concurrent replies accepted"
    elif not sum(counts):
        why = "the server accepted no draft in the concurrent replies, so concurrent drafting was not exercised"
    elif sampled and any(c.tensorfold.get("sampling") != "exact" for c in conc):
        why = "the server does not report exact fixed-seed sampling for every concurrent reply"
    else:
        return client.PASS, f"{len(conc)} concurrent replies equal the one-at-a-time ones{lane_note(lanes)}"
    return client.UNCHECKED, f"the replies agree, but {why}"


def differ(a: client.Reply, b: client.Reply) -> str | None:
    """Why two replies to the same request are not the same reply: text, token hash, finish reason, prompt and
    completion token counts, each where both report it; None when they are the same."""
    parts = []
    left, right = text_sha(a), text_sha(b)
    if left != right:
        parts.append(f"text {left}/{right}")
    if a.token_sha and b.token_sha and a.token_sha != b.token_sha:
        parts.append("token hashes")
    if a.finish_reason != b.finish_reason:
        parts.append("finish reason")
    for name, x, y in (("prompt tokens", a.prompt_tokens, b.prompt_tokens),
                       ("completion tokens", a.usage.get("completion_tokens"), b.usage.get("completion_tokens"))):
        if type(x) is int and type(y) is int and x != y:
            parts.append(f"{name} {x}/{y}")
    return ", ".join(parts) or None


def evidence(r: client.Reply, sampled: bool, length) -> list[tuple[str, bool, str]]:
    """(check, contradicts, detail) for each strict rule one reply's own evidence does not meet: contradicts is True
    for what the server reports and cannot be right, False for what it does not report. `length` is the exact prompt
    token count asked for, when one was."""
    out = []
    n = r.usage.get("completion_tokens")
    if n is None:
        out.append(("counts", False, "reports no completion token count"))
    elif type(n) is not int or n <= 0:
        out.append(("counts", True, "reports an invalid completion token count"))
    if r.prompt_tokens is None:
        out.append(("counts", False, "reports no prompt token count"))
    elif r.prompt_tokens <= 0:
        out.append(("counts", True, "reports an invalid prompt token count"))
    elif length is not None and r.prompt_tokens != length:
        out.append(("counts", True, f"the server counted {r.prompt_tokens} prompt tokens, asked {length}"))
    cached = r.cached_tokens
    if cached is None:
        out.append(("cache", False, "reports no cached-token count"))
    elif cached:
        out.append(("cache", True, f"reused {cached} cached prompt tokens"))
    label, want = r.tensorfold.get("sampling"), "exact" if sampled else "greedy"
    if label is None:
        out.append(("sampling", False, "does not report how it sampled"))
    elif label != want:            # the other known way means the server ignored the request; anything else is unknown
        out.append(("sampling", label == ("greedy" if sampled else "exact"), f"reports {label!r}, asked {want}"))
    sha = r.tensorfold.get("token_sha")
    if sha is None or isinstance(sha, str) and not sha.strip():     # absent, or blank: the server gave no hash
        out.append(("tokens", False, "has no token hash"))
    elif not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{1,64}", sha):
        out.append(("tokens", True, "reports a malformed token hash"))
    if bad_accepted(r):
        out.append(("drafts", True, "reports an invalid accepted draft count"))
    return out


def overlap(batch: dict, size: int, lanes: int) -> tuple[int, str]:
    """(code, line) for one concurrent group's ledger batch: what /v1/load showed while the group was open."""
    peak = batch["peak_running"]
    if peak > lanes:
        return client.FAIL, f"{peak} requests ran at once on a {lanes}-lane server, contradicting its lane ledger"
    if lanes < 2:
        return client.UNCHECKED, f"server lanes {lanes}: the requests queued, batching was not exercised"
    if size < 2:
        return client.UNCHECKED, "1 prompt: no second request to overlap"
    if batch["samples"] == 0:
        return client.UNCHECKED, f"no valid /v1/load reading fell inside the group ({batch['read_errors']} unreadable)"
    if peak > size:
        return client.FAIL, f"{peak} running for a group of {size}: the server was not dedicated"
    need = min(size, lanes)
    if peak < need:
        return client.UNCHECKED, f"{peak} request{'s' if peak != 1 else ''} seen running at once, {size} sent together"
    return client.PASS, (f"{peak} of {lanes} lanes busy at once ({batch['samples']} readings, {batch['read_errors']} "
                         f"unreadable, up to {batch['peak_waiting']} waiting)")


def start_orders(count: int, groups: int) -> list:
    """(name, prompt indexes in start order) per concurrent group: as listed, reversed, then rotations; when there are
    fewer distinct orders than groups, they repeat from the first."""
    orders = [("listed", tuple(range(count)))]
    if count > 1:
        orders.append(("reversed", tuple(range(count - 1, -1, -1))))
    for k in range(1, count):
        turned = tuple(range(count)[k:]) + tuple(range(count)[:k])
        if all(turned != seen for _, seen in orders):
            orders.append((f"rotate {k}", turned))
    return [orders[k % len(orders)] for k in range(groups)]


def exact_prompt(question: str, length: int, seed: int, cpt: float) -> str:
    """`question` behind prose of its own (seeded): exactly `length` tokens as the server's chat template counts
    them, the last few made up of a one-token word so the count lands exactly."""
    from lengthcheck import PAD, count
    least = count(TAIL + question)
    if length < least:
        raise client.ApiError(f"--lengths {length} is below the {least} tokens of the shortest chat prompt")
    units = client.filler_units(client.sentence, int(0.97 * (length - least)), seed, cpt)
    text = " ".join(units)
    for _ in range(10):
        measured = count(text + TAIL + question)
        if measured == length:
            return text + TAIL + question
        if measured > length:
            # Back off proportionally, not one remote tokenization per excess sentence.
            text = text[:int(len(text) * .97 * (length - least) / (measured - least))].rpartition(" ")[0]
        else:
            text += PAD * (length - measured)
    raise client.ApiError(f"could not build a prompt of exactly {length} tokens")


def wait_idle() -> dict:
    """A dedicated server between strict requests: no lane held, nothing queued, no chat handler draining."""
    until = time.monotonic() + IDLE_WAIT_S
    while True:
        load = client.settled_load()
        if client.load_counts(load) == (0, 0) and load.get("http_active", {}).get("chat_completions") == 0:
            return load
        if time.monotonic() >= until:
            raise client.ApiError("the server is not idle: --require-overlap needs a server dedicated to this check")
        time.sleep(0.05)


def concurrent(order, prompts, max_tokens, sampling, samples) -> tuple[list, dict]:
    """The replies to every prompt, each request released by one barrier and started in `order` a small stagger
    apart, with the ledger batch the group was open for."""
    gate = threading.Barrier(len(order) + 1)
    out, errors = [None] * len(prompts), []

    def worker(slot, i):
        try:
            gate.wait(timeout=30)
            time.sleep(slot * ORDER_STAGGER_S)
            out[i] = ask(prompts[i], max_tokens, **sampling)
        except (client.ApiError, threading.BrokenBarrierError) as exc:
            errors.append(str(exc) or type(exc).__name__)

    threads = [threading.Thread(target=worker, args=(slot, i)) for slot, i in enumerate(order)]
    samples.begin()
    try:
        for t in threads:
            t.start()
        gate.wait(timeout=30)
        for t in threads:
            t.join()
    except threading.BrokenBarrierError:
        for t in threads:
            t.join()
        raise client.ApiError("the concurrent group did not start together") from None
    finally:
        batch = samples.close()
    if errors or any(r is None for r in out):
        raise client.ApiError(f"a concurrent request failed: {errors[0] if errors else 'no reply'}")
    return out, batch


def strict(a, prompts, lengths, sampling) -> int:
    """--require-overlap: repeated one-at-a-time passes and several concurrent groups, each judged on the server's
    evidence. Every check prints PASS, FAIL or UNCHECKED; the exit code is the worst of them."""
    import cache_parity
    import qualification
    lanes = wait_idle()["lanes"]
    funded = cache_parity.funded()
    if funded != 0:
        raise client.ApiError("need the prompt cache off: " + (f"the server funded {funded} bytes" if funded is not None
                                                              else "/v1/memory does not name its budget"))
    samples = qualification.LaneSamples()
    stop = threading.Event()

    def monitor():
        while not stop.wait(qualification.LANE_SAMPLE_S):
            samples.sample()

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    passes = []            # one Pass a serial pass, a "draft": false pass or a concurrent group
    try:
        controls = [("serial", {})]
        if not a.plain:
            controls.append(("nodraft", {"draft": False}))
        for way, extra in controls:
            for k in range(a.repeats):
                replies, batches = [], []
                for q in prompts:
                    wait_idle()
                    samples.begin()
                    replies.append(ask(q, a.max_tokens, **sampling, **extra))
                    batches.append(samples.close())
                passes.append(Pass(way, f"{way} pass {k + 1}", replies, batches))
        for k, (name, order) in enumerate(start_orders(len(prompts), a.orders)):
            wait_idle()
            replies, batch = concurrent(order, prompts, a.max_tokens, sampling, samples)
            passes.append(Pass("conc", f"conc group {k + 1}", replies, [batch], name))
    finally:
        stop.set()
        watcher.join()

    serial, nodraft, groups = ([p for p in passes if p.way == way] for way in ("serial", "nodraft", "conc"))
    reference = serial[0].replies
    every = [(p.label, i, r) for p in passes for i, r in enumerate(p.replies)]
    bad, gaps = {}, {}    # check -> [(where, detail)]: what contradicts the requests, and what the server left unreported

    def note(check, where, detail, contradicts):
        (bad if contradicts else gaps).setdefault(check, []).append((where, detail))

    for p in passes[1:]:                       # every reply is the reply the first serial pass got
        for i, r in enumerate(p.replies):
            where = f"{p.label} prompt {i + 1}"
            if moved := differ(reference[i], r):
                note("parity", where, f"differs from the first serial pass ({moved})", True)
    for label, i, r in every:                  # and each one's own evidence holds
        for check, contradicts, detail in evidence(r, a.sampled, lengths[i] if lengths else None):
            note(check, f"{label} prompt {i + 1}", detail, contradicts)
    for p in serial + nodraft:                 # one at a time: nothing else may hold a lane meanwhile
        for i, b in enumerate(p.batches):
            where = f"{p.label} prompt {i + 1}"
            if b["peak_running"] > 1:
                note("repeats", where, f"{b['peak_running']} requests ran at once during a one-at-a-time pass: "
                     "the server was not dedicated", True)
            elif b["samples"] == 0:
                note("repeats", where, "no valid /v1/load reading fell inside it", False)
            elif b["peak_running"] == 0:
                note("repeats", where, "no active request observed during the solo pass", False)
    # Drafting: the plain probe's rule for --plain, else judge_draft per serial pass and judge_conc per group.
    for p in passes:
        if a.plain:
            if any(bad_accepted(r) or flag(r) is True or accepted(r) for r in p.replies):
                note("drafts", p.label, "the server reports drafting on", True)
            elif not all(flag(r) is False for r in p.replies):
                note("drafts", p.label, "the server did not confirm drafting was off for every reply", False)
        elif p.way == "nodraft":
            if any(bad_accepted(r) or flag(r) is True or accepted(r) for r in p.replies):
                note("drafts", p.label, 'the server reports drafts on for "draft": false requests', True)
            elif not all(flag(r) is False for r in p.replies):
                note("drafts", p.label, 'the server does not report drafting off for the "draft": false replies', False)
        else:   # judge_draft and judge_conc hold every rule: the control not drafted, parity, each way's flag and
                # accepted drafts, token hashes and, sampled, the label; a control pass is judged with its own pass
            code, line = (judge_draft(p.replies, nodraft[serial.index(p)].replies, a.sampled) if p.way == "serial"
                          else judge_conc(reference, p.replies, a.sampled, lanes))
            if code != client.PASS:
                note("drafts", p.label, line, code == client.FAIL)
    saw = [(p.label, p.order, *overlap(p.batches[0], len(prompts), lanes)) for p in groups]
    code = client.FAIL if bad or any(c == client.FAIL for _, _, c, _ in saw) else \
        client.UNCHECKED if gaps or any(c == client.UNCHECKED for _, _, c, _ in saw) else client.PASS
    lines = [("PASS parity: every reply equals the first serial pass "
              f"({len(every)} replies)") if "parity" not in bad else
             "FAIL parity: " + "; ".join(f"{w} {d}" for w, d in bad["parity"][:6])
             + (f"; and {len(bad['parity']) - 6} more" if len(bad["parity"]) > 6 else "")]
    if "repeats" not in bad and "repeats" not in gaps:
        lines.append(f"PASS repeats: {a.repeats} serial passes, one request at a time")
    if "drafts" not in bad and "drafts" not in gaps:
        if a.plain:
            lines.append(f"PASS drafts: off for every reply ({len(every)})")
        else:
            on = sum(len(p.replies) for p in serial + groups)
            drew = sum(accepted(r) or 0 for p in serial + groups for r in p.replies)
            lines.append(f"PASS drafts: on for {on} drafted replies ({drew} drafts accepted), "
                         f'off for {sum(len(p.replies) for p in nodraft)} "draft": false replies')
    if "parity" not in bad and not any(c in bad or c in gaps for c in ("cache", "sampling", "counts", "tokens")):
        lines.append(f"PASS cache: 0 cached prompt tokens on every reply ({len(every)})")
        lines.append(f"PASS sampling: {'exact' if a.sampled else 'greedy'} on every reply ({len(every)})")
        lines.append(f"PASS counts: prompt and completion tokens agree on every reply ({len(every)})")
        lines.append(f"PASS tokens: a token hash on every reply ({len(every)})")
    for bucket, verdict in ((bad, "FAIL"), (gaps, "UNCHECKED")):
        for check in ("repeats", "drafts", "cache", "sampling", "counts", "tokens"):
            if items := bucket.get(check):
                lines.append(f"{verdict} {check}: " + "; ".join(f"{where} {detail}" for where, detail in items[:6])
                             + (f"; and {len(items) - 6} more" if len(items) > 6 else ""))
    lines += [f"{VERDICT[c]} overlap (group {label.split()[-1]}, {order}): {line}" for label, order, c, line in saw]
    if all(c == client.PASS for _, _, c, _ in saw):
        names = ", ".join(order for _, order, _, _ in saw)
        peaks = ", ".join(str(n) for n in sorted({p.batches[0]["peak_running"] for p in groups}))
        lines.append(f"PASS overlap: {len(groups)} concurrent groups ({names}), {peaks} of {lanes} lanes busy at once in each")
    print(f"strict: {len(prompts)} prompts, server lanes {lanes}, prompt cache off, {len(every)} replies", flush=True)
    print("\n".join(lines), flush=True)
    if groups and all(c == client.PASS for _, _, c, _ in saw):
        print("overlap: the ledger shows requests holding lanes together; it does not show that the engine ran them in "
              "one CUDA batch", flush=True)
    print("exact:", VERDICT[code], flush=True)
    return code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--prompts", type=int, default=len(PROMPTS), help=f"how many of the {len(PROMPTS)} prompts")
    padding = p.add_mutually_exclusive_group()
    padding.add_argument("--pad", default="0", help="~tokens of prose before each question (100, 1k, 3k; default none)")
    padding.add_argument("--lengths", default="", help="exact prompt token counts, e.g. 4096,8193: every question once "
                     "per count, behind prose of its own measured with /tokenize")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plain", action="store_true", help="verify serial/concurrent parity with server-side drafting off")
    mode.add_argument("--sampled", action="store_true", help="verify fixed-seed sampled parity on a drafted server")
    p.add_argument("--require-overlap", action="store_true",
                   help="strict: a dedicated idle loopback server with the prompt cache off; repeated passes, concurrent "
                        "groups in several start orders, and a /v1/load reading inside each group showing requests "
                        "running together (see above)")
    p.add_argument("--repeats", type=int, help="strict: serial and \"draft\": false passes, each prompt once a pass "
                   "(default 2, at least 2)")
    p.add_argument("--orders", type=int, help="strict: concurrent groups, each started in another order (default 3)")
    a = p.parse_args()
    if not a.require_overlap and (a.repeats is not None or a.orders is not None):
        p.error("--repeats and --orders go with --require-overlap")
    if a.require_overlap and ((a.repeats is not None and a.repeats < 2) or (a.orders is not None and a.orders < 1)):
        p.error("--repeats is at least 2 and --orders at least 1")
    a.repeats, a.orders = a.repeats or 2, a.orders or 3
    prompts = PROMPTS[:max(1, min(a.prompts, len(PROMPTS)))]
    if a.require_overlap and urlsplit(client.endpoint()).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise client.ApiError("--require-overlap needs a dedicated loopback server (API_URL)")
    client.model_id()
    pad = client.parse_size(a.pad) if a.pad not in ("", "0") else 0
    lengths = []            # the exact token count asked for, per prompt (empty without --lengths)
    if a.lengths:
        try:
            counts = sorted({int(n) for n in a.lengths.split(",")})
        except ValueError:
            raise client.ApiError(f"--lengths takes whole numbers separated by commas, not {a.lengths!r}") from None
        if counts[0] < 1 or counts[-1] > 1048576 or len(counts) * len(prompts) > 32:
            raise client.ApiError("--lengths needs 1–1048576 tokens and at most 32 requests per group")
        cpt, _ = client.calibrate(client.sentence, 7)
        if not 0 < cpt <= 64:
            raise client.ApiError("unusable characters per token for exact sizing")
        questions = prompts
        prompts = [exact_prompt(q, n, 50 + i + 7919 * k, cpt) for k, n in enumerate(counts) for i, q in enumerate(questions)]
        lengths = [n for n in counts for _ in questions]
        print(f"prompts of exact token counts: {lengths}")
    elif pad:
        cpt, _ = client.calibrate(client.sentence, 7)
        prompts = [" ".join(client.filler_units(client.sentence, pad, 50 + i, cpt)) + "\n\n" + q
                   for i, q in enumerate(prompts)]
        sizes = [client.count_tokens(q) for q in prompts]
        print(f"prompts padded to ~{pad} tokens: {sizes}")
    try:
        lanes = client.load_status()["lanes"]  # /v1/load: /health names no lane count once keys are set
    except client.ApiError:
        lanes = None

    sampling = {"temperature": 0.8, "top_k": 20, "top_p": 0.95} if a.sampled else {}
    if a.require_overlap:
        return strict(a, prompts, lengths, sampling)
    serial = [ask(q, a.max_tokens, **sampling) for q in prompts]
    nodraft = [] if a.plain else [ask(q, a.max_tokens, draft=False, **sampling) for q in prompts]
    conc = [None] * len(prompts)
    errors = []

    def worker(i):
        try:
            conc[i] = ask(prompts[i], a.max_tokens, **sampling)
        except client.ApiError as exc:
            errors.append(str(exc))
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise client.ApiError(f"a concurrent request failed: {errors[0]}")

    if a.plain:
        replies = (*serial, *conc)
        if any(bad_accepted(r) for r in replies):
            print("FAIL plain: invalid accepted draft count")
            return client.FAIL
        if any(flag(r) is True or accepted(r) for r in replies):
            print("FAIL plain: the server reports drafting on")
            return client.FAIL
        for i, (s, c) in enumerate(zip(serial, conc)):
            if not same(s, c):
                print(f"FAIL plain: prompt {i + 1} differs serial/concurrent "
                      f"(text {text_sha(s)}/{text_sha(c)}, tokens {s.token_sha}/{c.token_sha}, "
                      f"finish {s.finish_reason}/{c.finish_reason})")
                return client.FAIL
        if not all(flag(r) is False for r in replies):
            print("UNCHECKED plain: the server did not confirm drafting was off for every reply")
            return client.UNCHECKED
        if not all(r.token_sha for r in replies):
            print("UNCHECKED plain: a reply lacks a token hash")
            return client.UNCHECKED
        print(f"PASS plain: {len(prompts)} serial/concurrent replies match with drafting off{lane_note(lanes, True)}")
        return client.PASS

    def tok(r):
        return r.token_sha or "-"
    print(f"{'#':>2}  {'serial':<12} {'nodraft':<12} {'conc':<12}  token sha serial/nodraft/conc       accepted  finish")
    for i, (s, n, c) in enumerate(zip(serial, nodraft, conc)):
        acc = accepted(s)
        print(f"{i:>2}  {text_sha(s):<12} {text_sha(n):<12} {text_sha(c):<12}  {tok(s)}/{tok(n)}/{tok(c)}  "
              f"{acc if acc is not None else '-':>8}  {s.finish_reason}"
              + ("" if same(s, n) else "  NODRAFT DIFFERS") + ("" if same(s, c) else "  CONC DIFFERS"))
    for i, (s, n, c) in enumerate(zip(serial, nodraft, conc)):
        if not (same(s, n) and same(s, c)):
            print(f"  #{i} serial : {s.content[:160]!r}\n  #{i} nodraft: {n.content[:160]!r}\n  #{i} conc   : {c.content[:160]!r}")

    draft, draft_line = judge_draft(serial, nodraft, a.sampled)
    conc_code, conc_line = judge_conc(serial, conc, a.sampled, lanes)
    print(f"{VERDICT[draft]} draft: {draft_line}")
    print(f"{VERDICT[conc_code]} conc: {conc_line}")
    worst = client.FAIL if client.FAIL in (draft, conc_code) else \
        client.UNCHECKED if client.UNCHECKED in (draft, conc_code) else client.PASS
    print("exact:", VERDICT[worst], flush=True)
    return worst


if __name__ == "__main__":
    client.run(main)
