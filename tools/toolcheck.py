#!/usr/bin/env python3
"""Tool calling: typed arguments (whole and streamed), a tool-result turn, and forced tool choice under drafting.

Usage: tools/toolcheck.py      (API_URL / PORT / MODEL / API_KEY as in client.py; thinking off, greedy)
Checks, each printed PASS or FAIL:
  1. call:           a reply calls add_tags with doc_id the integer 42 and tags a JSON array holding urgent, finance, q3.
  2. stream:         the same request streamed; the argument deltas joined give the same typed arguments.
  3. result:         the conversation goes on with the tool's result (a role "tool" message); the next reply is text,
                     not another call, and quotes the confirmation code that only the tool result held.
  4. required:       tool_choice "required" on a prompt that asks for no tool: the reply still calls offered tools.
  5. named:          tool_choice names get_weather on the prompt that asks for add_tags: every call is get_weather.
                     In 4 and 5 every call's arguments are a JSON object that fits the tool's schema (its required
                     keys, each property's type, each array item's type) and the reply finishes in tool_calls.
  6. named-draft:    a named add_tags call with drafts on and with drafts off: both replies are such schema-valid
                     calls with the same tokens (the grammar holds under drafting), and each reports the draft mode
                     it was asked for. UNCHECKED when the server drafts but accepted no draft or does not report a
                     reply's mode; left out only when the server reports that it does not draft (DRAFTS=0).
  7. none:           tool_choice "none": the reply is text, with no call.
  8. result-newline: as check 3 with the tool result ending in a newline, and in spaces and a newline.
Exit 0 all pass, 1 any fails, 2 could not run, 3 nothing failed but a check could not be verified.
"""
import json
import sys

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import client  # noqa: E402

TOOLS = [{"type": "function", "function": {
    "name": "add_tags", "description": "Attach tags to a document.",
    "parameters": {"type": "object", "required": ["doc_id", "tags"], "properties": {
        "doc_id": {"type": "integer", "description": "The document id."},
        "tags": {"type": "array", "items": {"type": "string"}, "description": "The tags to attach."}}}}}]
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "required": ["city"], "properties": {
        "city": {"type": "string", "description": "The city name."}}}}}
ASK = [{"role": "user", "content": "Tag document 42 with 'urgent', 'finance' and 'q3' using the tool. "
                                   "Then tell me the confirmation code the tool returns."}]
HELLO = [{"role": "user", "content": "Say hello in one short sentence."}]
WANT_TAGS = {"urgent", "finance", "q3"}
CODE = "TAGGED-58213-KESTREL"


def named(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def check_call(r: client.Reply, how: str):
    """(ok, why, call) for the first add_tags call of a reply."""
    if not r.tool_calls:
        return False, f"{how}: no tool call (finish {r.finish_reason}, content {r.content.strip()[:120]!r})", None
    for c in r.tool_calls:
        print(f"  {how} tool call {c['name']}({c['arguments']})  id={c['id']}")
    c = r.tool_calls[0]
    if c["name"] != "add_tags":
        return False, f"{how}: called {c['name']!r}, not add_tags", c
    try:
        args = json.loads(c["arguments"]) if isinstance(c["arguments"], str) else c["arguments"]
    except ValueError:
        return False, f"{how}: arguments are not JSON: {c['arguments']!r}", c
    if not isinstance(args, dict):
        return False, f"{how}: arguments are not a JSON object: {args!r}", c
    tags, doc = args.get("tags"), args.get("doc_id")
    if not isinstance(tags, list):
        return False, f"{how}: tags is {type(tags).__name__} {tags!r}, not a JSON array", c
    if not all(isinstance(t, str) for t in tags):
        return False, f"{how}: tags holds non-strings: {tags!r}", c
    if not WANT_TAGS <= {t.strip().lower() for t in tags}:
        return False, f"{how}: tags {tags!r} miss {sorted(WANT_TAGS - {t.strip().lower() for t in tags})}", c
    if isinstance(doc, bool) or not isinstance(doc, int) or doc != 42:
        return False, f"{how}: doc_id is {doc!r} ({type(doc).__name__}), not the integer 42", c
    if r.finish_reason != "tool_calls":
        return False, f"{how}: typed arguments, but finish_reason is {r.finish_reason!r}, not 'tool_calls'", c
    return True, f"{how}: tags is a JSON array {tags}, doc_id the integer 42, finish tool_calls", c


# The types used by the two offered schemas. Exact matches exclude bool for integer.
ARG_TYPES = {"object": dict, "array": list, "integer": int, "string": str}


def schema_error(value, schema: dict, where: str):
    """Why `value` does not fit a function's parameter `schema`, else None. It judges the type, an object's required
    keys and properties and an array's items; other schema keywords are not judged."""
    kind = schema["type"]
    if type(value) is not ARG_TYPES[kind]:
        article = "an" if kind[0] in "aeiou" else "a"
        return f"{where} is {value!r} ({type(value).__name__}), not {article} {kind}"
    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if key not in value:
                return f"required key {key!r} is missing"
        for key, sub in (schema.get("properties") or {}).items():
            if key in value:
                wrong = schema_error(value[key], sub, f"{where}.{key}" if where else key)
                if wrong:
                    return wrong
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            wrong = schema_error(item, schema["items"], f"{where}[{i}]")
            if wrong:
                return wrong
    return None


def forced_call(r: client.Reply, how: str, offered: dict):
    """(ok, why) for a reply that had to call one of `offered` (tool name -> parameter schema): every call is to an
    offered tool with a JSON object of arguments that fits its schema, and the reply finished in tool_calls."""
    if not r.tool_calls:
        return False, f"{how}: no tool call (finish {r.finish_reason}, content {r.content.strip()[:120]!r})"
    for c in r.tool_calls:
        name, raw = c["name"], c["arguments"]
        if not isinstance(name, str) or name not in offered:
            return False, f"{how}: called {name!r}, not {' or '.join(sorted(offered))}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            return False, f"{how}: {name} arguments are not JSON: {raw!r}"
        if not isinstance(args, dict):
            return False, f"{how}: {name} arguments are not a JSON object: {args!r}"
        wrong = schema_error(args, offered[name], "")
        if wrong:
            return False, f"{how}: {name} arguments {raw!r}: {wrong}"
    if r.finish_reason != "tool_calls":
        return False, f"{how}: finish_reason is {r.finish_reason!r}, not 'tool_calls'"
    called = ", ".join(f"{c['name']}({c['arguments']})" for c in r.tool_calls)
    return True, f"{how}: called {called}, finish tool_calls"


def named_draft(tools, schema):
    """(ok, why) for a forced add_tags call made with drafts on and with drafts off, or None when the server reports
    that it does not draft: there is then no drafted reply to compare."""
    how = "named-draft"
    choice = named("add_tags")
    drafted = client.chat(ASK, max_tokens=512, tools=tools, tool_choice=choice)
    plain = client.chat(ASK, max_tokens=512, tools=tools, tool_choice=choice, draft=False)
    offered = {"add_tags": schema}
    for mode, r in (("drafted", drafted), ("draft-off", plain)):
        ok, why = forced_call(r, f"{how} ({mode})", offered)
        if not ok:
            return False, why
    on, off = drafted.tensorfold.get("drafts"), plain.tensorfold.get("drafts")
    if off is True:
        return False, f'{how}: the server reports drafts on for the "draft": false reply'
    if plain.speculative.get("accepted", 0) != 0:
        return False, f"{how}: draft-off reply reports accepted drafts"
    if on is False and off is False:
        print(f"SKIP {how}: this server does not draft, so there is no drafted reply to compare")
        return None
    calls = [[(c["name"], c["arguments"]) for c in r.tool_calls] for r in (drafted, plain)]
    if calls[0] != calls[1] or drafted.token_sha != plain.token_sha:
        return False, (f"{how}: the drafted reply {calls[0]} ({drafted.token_sha}) differs from the "
                       f"draft-off reply {calls[1]} ({plain.token_sha})")
    if not drafted.token_sha:
        return False, f"{how}: the calls are equal, but the server gave no token hash, so the tokens are not compared"
    if on is not True:                   # False with an unreported draft-off mode, or no flag at all: not a plain server
        return None, (f"{how}: the replies match, but the server does not report whether the drafted reply ran with "
                      "drafts, so drafts on and off were not compared")
    if off is not False:
        return None, (f'{how}: the replies match, but the server does not report drafting off for the "draft": false '
                      "reply, so drafts on and off were not compared")
    accepted = drafted.speculative.get("accepted")
    if accepted is not None and (type(accepted) is not int or accepted < 0):
        return False, f"{how}: invalid accepted draft count"
    if not accepted:
        return None, f"{how}: the replies match, but the server accepted no draft in the forced call"
    return True, f"{how}: drafted and draft-off replies match ({drafted.token_sha}), {accepted} drafted tokens accepted"


def after_result(turn, how: str, used: str):
    """(ok, why) for the reply to a conversation ending in a tool result: text that quotes the code, not a call."""
    r = client.chat(turn, max_tokens=256, tools=TOOLS)
    text = r.content.strip()
    if r.tool_calls:
        return False, (f"{how}: answered the tool result with another call {r.tool_calls[0]['name']}"
                       f"({r.tool_calls[0]['arguments']}) instead of text")
    if CODE.lower() not in text.lower():
        return False, f"{how}: the reply after the tool result lacks the code {CODE}: {text[:160]!r}"
    return True, f"{how}: after {used}, the reply quotes {CODE}: {text[:100]!r}"


def main() -> int:
    results = []                         # (True | False | None for unchecked, why)
    r1 = client.chat(ASK, max_tokens=512, tools=TOOLS)
    ok, why, call = check_call(r1, "call")
    results.append((ok, why))
    r2 = client.chat(ASK, max_tokens=512, tools=TOOLS, stream=True)
    results.append(check_call(r2, "stream")[:2])

    if ok:
        used, args = "the server's own call and its result", call["arguments"]
        call_id = call["id"] or "call_0"
    else:
        used, args, call_id = "a written call (check 1 failed) and its result", json.dumps({"doc_id": 42, "tags": sorted(WANT_TAGS)}), "call_0"
    result = json.dumps({"ok": True, "doc_id": 42, "tags_added": 3, "confirmation": CODE})

    def turn(tool_content):
        return ASK + [
            {"role": "assistant", "content": r1.content if ok else "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "add_tags", "arguments": args}}]},
            {"role": "tool", "tool_call_id": call_id, "name": "add_tags", "content": tool_content}]
    results.append(after_result(turn(result), "result", used))

    both = TOOLS + [WEATHER]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in both}
    results.append(forced_call(client.chat(HELLO, max_tokens=256, tools=both, tool_choice="required"),
                               "required", schemas))
    results.append(forced_call(client.chat(ASK, max_tokens=256, tools=both, tool_choice=named("get_weather")),
                               "named", {"get_weather": schemas["get_weather"]}))

    compared = named_draft(both, schemas["add_tags"])
    if compared is not None:
        results.append(compared)

    none = client.chat(ASK, max_tokens=64, tools=TOOLS, tool_choice="none")
    if none.tool_calls:
        results.append((False, f"none: called {none.tool_calls[0]['name']} although tool_choice is none"))
    elif not none.content.strip():
        results.append((False, "none: no call, but no text either"))
    else:
        results.append((True, f"none: text and no call: {none.content.strip()[:60]!r}"))

    newline = [after_result(turn(result + tail), "result-newline", f"a result ending in {tail!r}") for tail in ("\n", "  \n")]
    bad = [why for ok_i, why in newline if not ok_i]
    results.append((False, bad[0]) if bad else (True, "result-newline: a tool result ending in a newline, and in "
                                                      f"spaces and a newline, is still answered with text quoting {CODE}"))

    for ok_i, why in results:
        print({True: "PASS ", False: "FAIL ", None: "UNCHECKED "}[ok_i] + why)
    passed, failed = sum(ok_i is True for ok_i, _ in results), sum(ok_i is False for ok_i, _ in results)
    unchecked = len(results) - passed - failed
    print(f"toolcheck: {passed}/{len(results)} passed" + (f", {unchecked} unchecked" if unchecked else ""), flush=True)
    return client.FAIL if failed else client.UNCHECKED if unchecked else client.PASS


if __name__ == "__main__":
    client.run(main)
