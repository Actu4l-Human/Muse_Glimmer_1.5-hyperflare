#!/usr/bin/env python3
"""Prompt lengths around the engine's chunk edges: every length is answered, with and without drafts.

Usage: tools/lengthcheck.py [--edges 64,128,256,2052,3072,8192,16384] [--width 1]
API_URL / PORT / MODEL / API_KEY as in client.py. Greedy, thinking off, a reply of a few tokens.

For each edge E and each prompt length from E-width to E+width (exact token counts, measured with the server's
/tokenize), the prompt "Reply with exactly OK and nothing else." padded with a repeated word is sent twice: as the
server drafts by default, and with drafts off. A length passes when both replies arrive, the server counted the prompt
as asked, the reply is not empty and not one piece of text repeated, it stopped by itself, the two replies hold the
same tokens, and the server's evidence says one reply ran with drafts and the other without: it reports drafts on for
the first and off for the second, with a token hash for each. A length whose replies are fine and agree but lack that
evidence is UNCHECKED, not passed: a server that answers both requests without drafts (DRAFTS=0), one that reports no
draft flag, or one that gives no token hash. A "draft": false request the server drafted anyway (it reports drafts on,
or accepted drafts) fails the length. How many drafts a reply accepted is not judged: a reply of two tokens accepts
few. The default edges are the sizes this engine cuts prompts at: its 64-, 128- and 256-token marks, its prompt passes
of 3,072 rows (with several streams) and 8,192 rows (with one), twice the latter, and the row where its sparse attention
index starts selecting: a row whose key count `end` has `end / ratio` blocks beyond `top` selects its keys instead of
reading them all (fn_qsa_select_cl leaves it dense while `end / ratio <= top`), so with top 512 and ratio 4 every row
through 2,051 keys is dense and the 2,052nd is the first sparse one.

Another recipe's prefill bug answered junk only for prompts of 145 to 191 tokens; a check at one length cannot see that.
Exit 0 all pass, 1 any fails, 2 could not run, 3 nothing failed but drafting on and off was not confirmed everywhere.
"""
import argparse
import sys

sys.dont_write_bytecode = True
import client  # noqa: E402

ASK = "Reply with exactly OK and nothing else."
PAD = " lamp"            # one token each time it is repeated; verified against /tokenize before any request
QSA_TOP, QSA_RATIO = 512, 4     # the index's selected blocks a row and the keys a block holds (contract_qsa_ref.zig)
SPARSE_AT = (QSA_TOP + 1) * QSA_RATIO    # 2,052: the first key count whose whole blocks exceed QSA_TOP
EDGES = (64, 128, 256, SPARSE_AT, 3072, 8192, 16384)


def count(text: str) -> int:
    reply = client.post_json("/tokenize", {
        "model": client.model_id(), "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True}, 600)
    n = reply.get("count") if isinstance(reply, dict) else None
    if type(n) is not int or n <= 0:
        raise client.ApiError("/tokenize gave no token count for a chat prompt")
    return n


def ask(text: str, **extra):
    """(reply, None) or (None, why) for one request; a refused or broken request is a finding, not a crash."""
    try:
        return client.chat([{"role": "user", "content": text}], max_tokens=16, timeout=600, **extra), None
    except client.ApiError as exc:
        return None, str(exc)


def judge(n: int, text: str):
    """(code, why) for prompt length n: PASS; FAIL with why; or UNCHECKED with why when both replies are fine and
    agree but the server did not show that one ran with drafts and the other without, or gave no token hashes."""
    replies = {}
    for label, extra in (("drafted", {}), ("draft-off", {"draft": False})):
        r, why = ask(text, **extra)
        if why:
            return client.FAIL, f"{label}: {why}"
        body = r.content.strip()
        if r.prompt_tokens != n:
            return client.FAIL, f"{label}: the server counted {r.prompt_tokens} prompt tokens"
        if not body:
            return client.FAIL, f"{label}: empty reply (finish {r.finish_reason})"
        if client.degenerate(body):
            return client.FAIL, f"{label}: one piece of text repeated: {body[:40]!r}"
        if r.finish_reason != "stop":
            return client.FAIL, f"{label}: finish {r.finish_reason!r}, not 'stop': {body[:40]!r}"
        replies[label] = r
    a, b = replies["drafted"], replies["draft-off"]
    if a.content != b.content or (a.token_sha and b.token_sha and a.token_sha != b.token_sha):
        return client.FAIL, (f"the drafted reply {a.content.strip()[:30]!r} differs from the draft-off reply "
                             f"{b.content.strip()[:30]!r} (tokens {a.token_sha}/{b.token_sha})")
    for r in (a, b):
        n_accepted = r.speculative.get("accepted")
        if n_accepted is not None and (type(n_accepted) is not int or n_accepted < 0):
            return client.FAIL, "invalid accepted draft count"
    if b.tensorfold.get("drafts") is True or b.speculative.get("accepted"):
        return client.FAIL, 'the server reports drafts on for the "draft": false request'
    if a.tensorfold.get("drafts") is not True or b.tensorfold.get("drafts") is not False:
        return client.UNCHECKED, "could not confirm both drafting on and drafting off"
    if not a.token_sha or not b.token_sha:
        return client.UNCHECKED, "missing token hash"
    return client.PASS, None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--edges", default=",".join(map(str, EDGES)), help="prompt lengths to straddle, in tokens")
    p.add_argument("--width", type=int, default=1, help="lengths checked on each side of an edge (default 1)")
    a = p.parse_args()
    try:
        edges = sorted({int(e) for e in a.edges.split(",")})
    except ValueError:
        raise client.ApiError(f"--edges takes whole numbers separated by commas, not {a.edges!r}") from None
    if a.width < 0 or not edges:
        raise client.ApiError("--width cannot be negative and --edges cannot be empty")
    base = count(ASK)
    if count(ASK + PAD * 7) - base != 7:
        raise client.ApiError(f"the pad word {PAD!r} is not one token each time on this server")
    lengths = sorted({n for e in edges for n in range(e - a.width, e + a.width + 1)})
    if lengths[0] < base:
        raise client.ApiError(f"the shortest prompt is {base} tokens; an edge of {edges[0]} with width {a.width} needs {lengths[0]}")
    failed = unchecked = 0
    for n in lengths:
        text = ASK + PAD * (n - base)
        if count(text) != n:
            raise client.ApiError(f"could not build a prompt of exactly {n} tokens")
        code, why = judge(n, text)
        if code == client.FAIL:
            failed += 1
            print(f"FAIL {n} prompt tokens: {why}", flush=True)
        elif code == client.UNCHECKED:
            unchecked += 1
            print(f"UNCHECKED {n} prompt tokens: {why}", flush=True)
    if failed:
        print(f"lengthcheck: FAIL: {failed} of {len(lengths)} prompt lengths"
              + (f", {unchecked} unchecked" if unchecked else ""), flush=True)
        return client.FAIL
    if unchecked:
        print(f"lengthcheck: UNCHECKED: insufficient evidence at {unchecked} of {len(lengths)} prompt lengths", flush=True)
        return client.UNCHECKED
    print(f"lengthcheck: PASS: {len(lengths)} prompt lengths around {', '.join(map(str, edges))}, drafted and draft-off",
          flush=True)
    return client.PASS


if __name__ == "__main__":
    client.run(main)
