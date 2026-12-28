"""Verdicts of toolcheck.py, lengthcheck.py and thinkcheck.py at the HTTP client boundary.

Each test swaps the client's requests for a server behaviour and asserts the tool's exit code: what a healthy
TensorFold 1.4.2 server answered on one DGX Spark passes, and each failure the check exists for fails.
"""
import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import client
import lengthcheck
import thinkcheck
import toolcheck

GOOD_ARGS = '{"doc_id":42,"tags":["urgent","finance","q3"]}'


def reply(content="", calls=(), finish="stop", drafts=True, accepted=5, reasoning="", reasoning_tokens=0,
          prompt_tokens=100, completion_tokens=10, token_sha="sha"):
    r = client.Reply()
    r.content, r.reasoning, r.finish_reason = content, reasoning, finish
    r.tool_calls = [{"id": f"call_{i}", "name": name, "arguments": args} for i, (name, args) in enumerate(calls)]
    r.usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
               "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
    r.tensorfold = {"drafts": drafts, "token_sha": token_sha}
    r.speculative = {"accepted": accepted if drafts else 0}
    return r


def run_tool(module, argv, chat, post_json=None):
    out = io.StringIO()
    patches = [patch.object(sys, "argv", argv), patch.object(client, "chat", side_effect=chat),
               patch.object(client, "model_id", return_value="test-model"), contextlib.redirect_stdout(out)]
    if post_json:
        patches.append(patch.object(client, "post_json", side_effect=post_json))
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return module.main(), out.getvalue()


class ToolCheckTest(unittest.TestCase):
    """Server behaviours for toolcheck.py: a dict of overrides on a server that does everything right."""

    def server(self, **wrong):
        def flagged(r, flag):
            """The reply's reported draft mode: True drafts on, False off, None no flag at all."""
            if flag is None:
                del r.tensorfold["drafts"]
            else:
                r.tensorfold["drafts"] = flag
            return r

        def chat(messages, **kw):
            choice = kw.get("tool_choice")
            last = messages[-1]
            if last["role"] == "tool":                                   # the turn after a tool result
                if wrong.get("newline_breaks_result") and last["content"].endswith("\n"):
                    return reply(calls=[("add_tags", GOOD_ARGS)], finish="tool_calls")
                return reply(f"Done: {toolcheck.CODE}")
            if choice == "none":
                if wrong.get("none_still_calls"):                        # text and a call: the call is the fault
                    return reply("Tagging now.", calls=[("add_tags", GOOD_ARGS)], finish="tool_calls")
                return reply("No tool.")
            drafts, sha = kw.get("draft") is not False, "sha"
            if wrong.get("draft_changes_forced") and not drafts:
                sha = "other"
            if isinstance(choice, dict):                                 # a named function
                name, which = choice["function"]["name"], int(not drafts)  # which: 0 drafted, 1 draft off
                if name == "add_tags":                                   # check 6's two replies
                    pair = wrong.get("forced", [(name, GOOD_ARGS)])      # one list of calls, or one list each
                    r = reply(calls=pair[which] if isinstance(pair[0], list) else pair, finish=wrong.get("forced_finish", "tool_calls"),
                              drafts=drafts, token_sha=sha, accepted=0 if wrong.get("no_drafts_accepted") else 5)
                    if "forced_accepted" in wrong:
                        r.speculative["accepted"] = wrong["forced_accepted"][which]
                    return flagged(r, wrong.get("forced_flags", (drafts, drafts))[which])
                args = wrong.get("named_args", '{"city":"Lisbon"}')
                if wrong.get("named_ignored"):
                    name, args = "add_tags", GOOD_ARGS                   # the prompt's tool, not the named one
                return reply(calls=wrong.get("named_calls", [(name, args)]), finish=wrong.get("named_finish", "tool_calls"),
                             drafts=drafts, token_sha=sha, accepted=5)
            if choice == "required":
                if wrong.get("required_answers_in_text"):
                    return reply("Hello there.")
                return reply(calls=wrong.get("required_calls", [("get_weather", '{"city":"Lisbon"}')]),
                             finish=wrong.get("required_finish", "tool_calls"), drafts=drafts)
            return reply(calls=[("add_tags", GOOD_ARGS)], finish="tool_calls")
        return chat

    def verdict(self, **wrong):
        return run_tool(toolcheck, ["toolcheck.py"], self.server(**wrong))

    def test_a_server_that_does_everything_right_passes_every_check(self):
        code, out = self.verdict()
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(out.count("PASS "), 8, out)
        self.assertIn("toolcheck: 8/8 passed", out)

    def test_each_tool_choice_failure_fails_the_check(self):
        for wrong, line in (("required_answers_in_text", "required:"), ("named_ignored", "named:"),
                            ("none_still_calls", "none:"), ("draft_changes_forced", "named-draft:"),
                            ("newline_breaks_result", "result-newline:")):
            with self.subTest(wrong=wrong):
                code, out = self.verdict(**{wrong: True})
                self.assertEqual(code, client.FAIL, out)
                failed = [l for l in out.splitlines() if l.startswith("FAIL ")]
                self.assertEqual(len(failed), 1, out)
                self.assertIn(line, failed[0])

    def test_a_forced_call_with_no_accepted_draft_is_unchecked_not_passed(self):
        code, out = self.verdict(no_drafts_accepted=True)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertIn("UNCHECKED named-draft:", out)
        self.assertNotIn("FAIL ", out)

    def test_a_server_without_drafts_skips_the_draft_comparison(self):
        def chat(messages, **kw):
            r = self.server()(messages, **kw)
            r.tensorfold["drafts"], r.speculative = False, {"accepted": 0}
            return r
        code, out = run_tool(toolcheck, ["toolcheck.py"], chat)
        self.assertEqual(code, client.PASS, out)
        self.assertIn("SKIP named-draft", out)
        self.assertIn("toolcheck: 7/7 passed", out)

    def test_a_server_that_reports_no_drafts_on_both_forced_replies_is_skipped_but_its_calls_are_still_judged(self):
        code, out = self.verdict(forced_flags=(False, False))
        self.assertEqual(code, client.PASS, out)
        self.assertIn("SKIP named-draft", out)
        self.assertIn("toolcheck: 7/7 passed", out)
        code, out = self.verdict(forced_flags=(False, False), forced=[("add_tags", '{"doc_id":"42","tags":[]}')])
        self.assertEqual(code, client.FAIL, out)
        self.assertNotIn("SKIP", out)
        self.assertIn("FAIL named-draft (drafted): add_tags arguments", out)

    MALFORMED = (  # (check, the calls of its reply, what the FAIL line says)
        ("named", [("get_weather", "{}")], "required key 'city' is missing"),
        ("named", [("get_weather", '{"town":"Lisbon"}')], "required key 'city' is missing"),
        ("named", [("get_weather", '{"city":null}')], "city is None (NoneType), not a string"),
        ("named", [("get_weather", '{"city":7}')], "city is 7 (int), not a string"),
        ("named", [("get_weather", '{"city":true}')], "city is True (bool), not a string"),
        ("named", [("get_weather", '["Lisbon"]')], "arguments are not a JSON object"),
        ("named", [("get_weather", '"Lisbon"')], "arguments are not a JSON object"),
        ("named", [("get_weather", None)], "arguments are not a JSON object"),
        ("named", [("get_weather", '{"city":')], "arguments are not JSON"),
        ("required", [("add_tags", '{"tags":["urgent"]}')], "required key 'doc_id' is missing"),
        ("required", [("add_tags", '{"doc_id":42}')], "required key 'tags' is missing"),
        ("required", [("add_tags", '{"doc_id":"42","tags":["urgent"]}')], "doc_id is '42' (str), not an integer"),
        ("required", [("add_tags", '{"doc_id":true,"tags":["urgent"]}')], "doc_id is True (bool), not an integer"),
        ("required", [("add_tags", '{"doc_id":42.5,"tags":["urgent"]}')], "doc_id is 42.5 (float), not an integer"),
        ("required", [("add_tags", '{"doc_id":42,"tags":"urgent"}')], "tags is 'urgent' (str), not an array"),
        ("required", [("add_tags", '{"doc_id":42,"tags":{"0":"urgent"}}')], "not an array"),
        ("required", [("add_tags", '{"doc_id":42,"tags":["urgent",3]}')], "tags[1] is 3 (int), not a string"),
        ("required", [("add_tags", '{"doc_id":42,"tags":[["urgent"]]}')], "tags[0] is ['urgent'] (list), not a string"),
    )

    def test_a_call_whose_json_breaks_the_tool_schema_fails_the_check(self):
        for check, calls, detail in self.MALFORMED:
            with self.subTest(check=check, calls=calls):
                code, out = self.verdict(**{f"{check}_calls": calls})
                self.assertEqual(code, client.FAIL, out)
                failed = [l for l in out.splitlines() if l.startswith("FAIL ")]
                self.assertEqual(len(failed), 1, out)
                self.assertTrue(failed[0].startswith(f"FAIL {check}: {calls[0][0]} arguments"), out)
                self.assertIn(detail, failed[0])

    def test_every_call_of_a_forced_reply_is_judged_not_only_the_first(self):
        weather = [("get_weather", '{"city":"Lisbon"}')]
        for check, calls, detail in (("required", weather + [("get_weather", '{"city":5}')], "not a string"),
                                     ("required", weather + [("send_email", "{}")], "not add_tags or get_weather"),
                                     ("named", weather + [("add_tags", GOOD_ARGS)], "not get_weather")):
            with self.subTest(check=check, calls=calls):
                code, out = self.verdict(**{f"{check}_calls": calls})
                self.assertEqual(code, client.FAIL, out)
                self.assertTrue(any(l.startswith(f"FAIL {check}:") and detail in l for l in out.splitlines()), out)
        code, out = self.verdict(required_calls=weather + [("add_tags", GOOD_ARGS)], named_calls=weather * 2)
        self.assertEqual(code, client.PASS, out)
        self.assertIn("toolcheck: 8/8 passed", out)

    def test_a_forced_reply_that_did_not_end_in_tool_calls_fails(self):
        for check, label in (("required", "required"), ("named", "named"), ("forced", "named-draft (drafted)")):
            with self.subTest(check=check):
                code, out = self.verdict(**{f"{check}_finish": "length"})
                self.assertEqual(code, client.FAIL, out)
                self.assertIn(f"FAIL {label}: finish_reason is 'length', not 'tool_calls'", out)

    def test_arguments_the_schemas_say_nothing_against_pass(self):
        code, out = self.verdict(required_calls=[("add_tags", '{"doc_id":42,"tags":["urgent","Later"],"note":"x"}')],
                                 named_calls=[("get_weather", {"city": "Lisbon", "days": 3})])
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(out.count("PASS "), 8, out)

    def test_the_draft_comparison_needs_valid_calls_even_when_both_replies_give_the_same_bad_one(self):
        for calls, detail in (([("add_tags", '{"doc_id":true,"tags":["urgent"]}')], "doc_id is True (bool), not an integer"),
                              ([("add_tags", "{}")], "required key 'doc_id' is missing"),
                              ([("add_tags", '{"doc_id":42,"tags":["urgent",7]}')], "tags[1] is 7 (int), not a string")):
            with self.subTest(calls=calls):
                code, out = self.verdict(forced=calls)
                self.assertEqual(code, client.FAIL, out)
                self.assertTrue(any(l.startswith("FAIL named-draft") and detail in l for l in out.splitlines()), out)
        code, out = self.verdict(forced=([("add_tags", GOOD_ARGS)], [("add_tags", '{"doc_id":42}')]))
        self.assertEqual(code, client.FAIL, out)
        self.assertIn("FAIL named-draft (draft-off): add_tags arguments", out)
        self.assertIn("required key 'tags' is missing", out)

    def test_the_draft_comparison_fails_when_the_draft_off_reply_reports_drafts_on(self):
        code, out = self.verdict(forced_flags=(True, True))
        self.assertEqual(code, client.FAIL, out)
        self.assertIn('FAIL named-draft: the server reports drafts on for the "draft": false reply', out)

    def test_named_draft_needs_real_acceptance_and_none_on_the_disabled_reply(self):
        for counts in ((-1, 0), (True, 0), ("yes", 0), (5, 1)):
            with self.subTest(counts=counts):
                code, out = self.verdict(forced_accepted=counts)
                self.assertEqual(code, client.FAIL, out)
                self.assertIn('FAIL named-draft:', out)

    def test_a_missing_draft_flag_is_unchecked_not_a_server_without_drafts(self):
        for flags, detail in (((None, False), "does not report whether the drafted reply ran with drafts"),
                              ((True, None), 'does not report drafting off for the "draft": false reply'),
                              ((None, None), "does not report whether the drafted reply ran with drafts"),
                              ((False, None), "does not report whether the drafted reply ran with drafts"),
                              (("false", "false"), "does not report whether the drafted reply ran with drafts")):
            with self.subTest(flags=flags):
                code, out = self.verdict(forced_flags=flags)
                self.assertEqual(code, client.UNCHECKED, out)
                self.assertNotIn("SKIP", out)
                self.assertNotIn("FAIL ", out)
                self.assertTrue(any(l.startswith("UNCHECKED named-draft:") and detail in l for l in out.splitlines()),
                                out)
                self.assertIn("toolcheck: 7/8 passed, 1 unchecked", out)


class LengthCheckTest(unittest.TestCase):
    def verdict(self, argv=(), base=31, **wrong):
        asked = []

        def post_json(path, body, timeout=3600):
            text = body["messages"][-1]["content"]
            n = base + text.count(lengthcheck.PAD)
            if wrong.get("pad_is_two_tokens"):
                n = base + 2 * text.count(lengthcheck.PAD)
            return {"count": n, "max_model_len": 262144}

        def chat(messages, **kw):
            n = base + messages[-1]["content"].count(lengthcheck.PAD)
            asked.append((n, kw.get("draft")))
            bad = wrong.get("bad_at", {})
            if n in bad:
                kind = bad[n]
                if kind == "junk":
                    return reply("!" * 16, finish="length", prompt_tokens=n)
                if kind == "empty":
                    return reply("", prompt_tokens=n)
                if kind == "error":
                    raise client.ApiError("/v1/chat/completions answered HTTP 500: grammar rejected a chosen token")
                if kind == "count":
                    return reply("OK", prompt_tokens=n + 1)
                if kind == "draft-differs" and kw.get("draft") is False:
                    return reply("OK", prompt_tokens=n, token_sha="other", drafts=False)
            control = kw.get("draft") is False
            result = reply(wrong.get("text", "OK"), prompt_tokens=n, drafts=not control)
            if control == wrong.get("control"):
                result.tensorfold.update(wrong["fields"])
            return result
        code, out = run_tool(lengthcheck, ["lengthcheck.py", *argv], chat, post_json)
        return code, out, asked

    def test_every_length_around_each_edge_is_asked_with_and_without_drafts(self):
        code, out, asked = self.verdict(["--edges", "64,256"])
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(sorted({n for n, _ in asked}), [63, 64, 65, 255, 256, 257])
        self.assertEqual(sorted(str(d) for n, d in asked if n == 64), ["False", "None"])
        self.assertIn("lengthcheck: PASS: 6 prompt lengths", out)

    def test_default_edges_cover_the_engine_chunk_sizes(self):
        code, out, asked = self.verdict()
        self.assertEqual(code, client.PASS, out)
        lengths = {n for n, _ in asked}
        for edge in (64, 128, 256, 3072, 8192, 16384):
            self.assertTrue({edge - 1, edge, edge + 1} <= lengths, edge)

    def test_each_kind_of_bad_reply_at_one_length_fails_and_names_that_length(self):
        for kind, detail in (("junk", "one piece of text repeated"), ("empty", "empty reply"), ("error", "HTTP 500"),
                             ("count", "prompt tokens"), ("draft-differs", "differs from the draft-off reply")):
            with self.subTest(kind=kind):
                code, out, _ = self.verdict(["--edges", "64,256"], bad_at={257: kind})
                self.assertEqual(code, client.FAIL, out)
                failed = [l for l in out.splitlines() if l.startswith("FAIL")]
                self.assertEqual(len(failed), 1, out)
                self.assertIn("257", failed[0])
                self.assertIn(detail, failed[0])

    def test_four_repetitions_of_one_piece_fail_and_three_do_not(self):
        """The rule the launcher's readiness check applies: one piece four times, the last possibly cut, is not a
        reply however short the piece; three whole repetitions are an ordinary short answer."""
        for text, code in (("!!!!", client.FAIL), ("好的好的好的好", client.FAIL), ("the the the the", client.FAIL),
                           (" very very very very ver", client.FAIL), ("!!!", client.PASS), ("OK.", client.PASS),
                           ("ha ha ha", client.PASS), ("2 + 2 = 4. 4 is even.", client.PASS)):
            with self.subTest(text=text):
                result, out, _ = self.verdict(["--edges", "64"], text=text)
                self.assertEqual(result, code, out)
                self.assertEqual("one piece of text repeated" in out, code == client.FAIL, out)
                self.assertEqual("lengthcheck: PASS" in out, code == client.PASS, out)

    def test_equality_requires_hashes_and_the_two_distinct_draft_modes(self):
        for control, fields, expected in (
            (False, {"token_sha": None}, client.UNCHECKED), (True, {"token_sha": " "}, client.UNCHECKED),
            (False, {"drafts": False}, client.UNCHECKED), (True, {"drafts": None}, client.UNCHECKED),
            (True, {"drafts": True}, client.FAIL),
        ):
            with self.subTest(control=control, fields=fields):
                code, out, _ = self.verdict(["--edges", "64"], control=control, fields=fields)
                self.assertEqual(code, expected, out)
                self.assertNotIn("lengthcheck: PASS", out)

    def test_an_edge_below_the_shortest_prompt_or_an_uneven_pad_cannot_run(self):
        with self.assertRaisesRegex(client.ApiError, "shortest prompt"):
            self.verdict(["--edges", "16"])
        with self.assertRaisesRegex(client.ApiError, "one token"):
            self.verdict(["--edges", "64"], pad_is_two_tokens=True)


class ThinkCheckTest(unittest.TestCase):
    def verdict(self, argv=(), **wrong):
        def chat(messages, **kw):
            budget, thinking = kw.get("thinking_token_budget"), kw.get("thinking")
            if not thinking:
                return reply("Seventeen.", reasoning_tokens=0)
            used = 469 if budget is None else budget + 1
            if wrong.get("budget_ignored") and budget is not None:
                used = 469
            if wrong.get("never_thinks"):
                used = 0
            answer = "" if wrong.get("empty_answer") and budget is not None else "Twenty-three remain."
            sha = "stream" if wrong.get("stream_differs") and kw.get("stream") and budget is not None else "sha"
            result = reply(answer, reasoning="step " * used, reasoning_tokens=used, finish="stop", token_sha=sha,
                           completion_tokens=used + 6)
            if kw.get("stream"):
                if wrong.get("reasoning_changed"):
                    result.reasoning = "different reasoning, same count"
                if wrong.get("truncated"):
                    result.finish_reason = "length"
                if wrong.get("no_hash"):
                    result.tensorfold.pop("token_sha")
                if wrong.get("no_count"):
                    result.usage.pop("completion_tokens")
                if wrong.get("negative_count"):
                    result.usage["completion_tokens_details"]["reasoning_tokens"] = -1
            return result
        return run_tool(thinkcheck, ["thinkcheck.py", *argv], chat)

    def test_a_server_that_honours_the_budget_passes(self):
        code, out = self.verdict()
        self.assertEqual(code, client.PASS, out)
        self.assertIn("thinkcheck: PASS", out)

    def test_each_budget_failure_fails_the_check(self):
        for wrong, detail in (("budget_ignored", "reasoning tokens"), ("empty_answer", "no answer"),
                              ("stream_differs", "streamed reply differs")):
            with self.subTest(wrong=wrong):
                code, out = self.verdict(**{wrong: True})
                self.assertEqual(code, client.FAIL, out)
                self.assertTrue(any(l.startswith("FAIL") and detail in l for l in out.splitlines()), out)

    def test_thinking_compares_the_entire_stream_not_only_answer_text(self):
        for field in ("reasoning_changed", "truncated", "negative_count", "no_hash", "no_count"):
            with self.subTest(field=field):
                code, out = self.verdict(["--budgets", "8"], **{field: True})
                self.assertEqual(code, client.UNCHECKED if field.startswith("no_") else client.FAIL, out)
                self.assertNotIn("thinkcheck: PASS", out)

    def test_large_unchecked_budget_does_not_hide_a_smaller_ignored_budget(self):
        code, out = self.verdict(['--budgets', '8,512'], budget_ignored=True)
        self.assertEqual(code, client.FAIL, out)
        self.assertIn('FAIL budget 8', out)
        self.assertIn('UNCHECKED budget 512', out)

    def test_independent_budget_checks_do_not_require_deterministic_sampling(self):
        args = ['--budget-only', '--budgets', '8']
        code, out = self.verdict(args, no_hash=True, reasoning_changed=True)
        self.assertEqual(code, client.PASS, out)
        self.assertNotIn('replies match', out)
        for error in ('truncated', 'negative_count', 'budget_ignored', 'empty_answer'):
            code, out = self.verdict(args, **{error: True})
            self.assertEqual(code, client.FAIL, out)
        code, out = self.verdict(args, no_count=True)
        self.assertEqual(code, client.UNCHECKED, out)

    def test_a_model_that_never_thinks_past_the_budget_is_unchecked(self):
        code, out = self.verdict(never_thinks=True)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertIn("UNCHECKED", out)


if __name__ == "__main__":
    unittest.main()
