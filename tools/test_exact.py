"""Check the exactness probe's verdicts at the HTTP client boundary."""
import contextlib
import io
import sys
import threading
import unittest
from unittest.mock import patch

import cache_parity
import client
import exact
import qualification


def reply_ok():
    r = client.Reply()
    r.content, r.finish_reason, r.tensorfold = "OK", "stop", {"drafts": False, "token_sha": "ab" * 12}
    return r


class ExactTest(unittest.TestCase):
    """The server's behaviour per class of request, each a (draft flag, text, token hash, accepted drafts) tuple for
    the serial requests (the main thread), the concurrent ones (other threads) and the "draft": false controls. None
    leaves the flag, hash or count out of the reply, as a server that does not report it does."""

    def run_probe(self, *, plain=True, prompts="1", serial=None, concurrent=None, control=(False, "same", "t", 0),
                  sampled=False, sampling="greedy", status={"lanes": 1}):
        def per_prompt(spec, default):
            if spec is None:
                spec = default
            if not isinstance(spec, list):
                spec = [spec] * int(prompts)
            return [s + default[len(s):] for s in spec]

        specs = {"serial": per_prompt(serial, (not plain, "same", "t", 0 if plain else 3)),
                 "concurrent": per_prompt(concurrent, (not plain, "same", "t", 0 if plain else 2)),
                 "control": per_prompt(control, (False, "same", "t", 0))}

        def reply(_messages, **kwargs):
            if kwargs.get("draft") is False:
                drafts, text, token_sha, accepted = specs["control"].pop(0)
            elif threading.current_thread() is threading.main_thread():
                drafts, text, token_sha, accepted = specs["serial"].pop(0)
            else:
                drafts, text, token_sha, accepted = specs["concurrent"].pop(0)
            result = client.Reply()
            result.content, result.finish_reason = text, "stop"
            if drafts is not None:
                result.tensorfold["drafts"] = drafts
            if kwargs["temperature"] > 0:                 # a sampled request: the server labels how it sampled
                result.tensorfold["sampling"] = sampling
            if token_sha is not None:
                result.tensorfold["token_sha"] = token_sha
            if accepted is not None:
                result.speculative["accepted"] = accepted
            return result

        args = ["exact.py", "--prompts", prompts] + (["--plain"] if plain else []) + (["--sampled"] if sampled else [])
        captured = io.StringIO()
        with (patch.object(sys, "argv", args), patch.object(client, "chat", side_effect=reply),
              patch.object(client, "model_id", return_value="test-model"),
              patch.object(client, "load_status", side_effect=None if status is not None else client.ApiError("refused"),
                           return_value=status),
              contextlib.redirect_stdout(captured)):
            code = exact.main()
        self.out = captured.getvalue()
        return code

    def test_plain_requires_explicitly_undrafted_equal_replies(self):
        self.assertEqual(self.run_probe(), client.PASS)
        self.assertEqual(self.run_probe(concurrent=(True, "same")), client.FAIL)
        self.assertEqual(self.run_probe(concurrent=(None, "same")), client.UNCHECKED)
        self.assertEqual(self.run_probe(concurrent=(False, "different")), client.FAIL)
        self.assertEqual(self.run_probe(serial=(False, "same", "other")), client.FAIL)    # another token hash
        self.assertEqual(self.run_probe(serial=(False, "same", None)), client.UNCHECKED)  # no token hash
        self.assertEqual(self.run_probe(serial=(False, "same", "t", 1)), client.FAIL)     # accepted drafts counted

    def test_a_difference_fails_even_where_the_token_hashes_are_missing(self):
        self.assertEqual(self.run_probe(serial=(None, "same", None), concurrent=(None, "different", None)), client.FAIL)
        self.assertIn("FAIL plain", self.out)

    def test_regular_probe_passes_only_on_the_server_s_evidence(self):
        self.assertEqual(self.run_probe(plain=False), client.PASS)
        self.assertIn("PASS draft: 1 drafted replies (3 drafts accepted)", self.out)
        self.assertIn("PASS conc: 1 concurrent replies equal the one-at-a-time ones", self.out)
        for served in ((False, "same"), (None, "same")):  # the server says it served without drafts, or does not say
            self.assertEqual(self.run_probe(plain=False, serial=served), client.UNCHECKED)
            self.assertNotIn("PASS draft", self.out)

    def test_each_way_needs_its_own_confirmed_draft_mode(self):
        for unconfirmed in ((None, "same"), (False, "same")):
            self.assertEqual(self.run_probe(plain=False, concurrent=unconfirmed), client.UNCHECKED)
            self.assertNotIn("PASS conc", self.out)
        self.assertEqual(self.run_probe(plain=False, control=(None, "same")), client.UNCHECKED)
        self.assertNotIn("PASS draft", self.out)
        for drafted in ((True, "same"), (False, "same", "t", 1), (None, "same", "t", 1)):
            self.assertEqual(self.run_probe(plain=False, control=drafted), client.FAIL)
            self.assertIn('FAIL draft: the server reports drafts on for "draft": false requests', self.out)

    def test_a_token_hash_is_required_on_every_reply(self):
        for where, label in (("serial", "PASS draft"), ("control", "PASS draft"), ("concurrent", "PASS conc")):
            drafted = where != "control"
            for none in (None, "", " "):
                self.assertEqual(self.run_probe(plain=False, **{where: (drafted, "same", none)}), client.UNCHECKED)
                self.assertNotIn(label, self.out)
        self.assertEqual(self.run_probe(serial=(None, "same", None)), client.UNCHECKED)  # --plain the same

    def test_parity_needs_an_accepted_draft_in_the_drafted_replies(self):
        for none_accepted in ((True, "same", "t", 0), (True, "same", "t", None)):
            self.assertEqual(self.run_probe(plain=False, serial=none_accepted), client.UNCHECKED)
            self.assertEqual(self.run_probe(plain=False, concurrent=none_accepted), client.UNCHECKED)
        for invalid in (-1, True, "3"):
            self.assertEqual(self.run_probe(plain=False, serial=(True, "same", "t", invalid)), client.FAIL)
            self.assertEqual(self.run_probe(plain=False, control=(False, "same", "t", invalid)), client.FAIL)
        # a reply that differs fails, whatever evidence is missing beside it
        self.assertEqual(self.run_probe(plain=False, serial=(True, "different", None, 0)), client.FAIL)
        self.assertEqual(self.run_probe(plain=False, serial=(True, "different", "t", None)), client.FAIL)

    def test_one_accepted_draft_among_the_replies_of_a_way_is_evidence(self):
        zero, some = (True, "same", "t", 0), (True, "same", "t", 4)
        self.assertEqual(self.run_probe(plain=False, prompts="2", serial=[zero, some]), client.PASS)
        self.assertEqual(self.run_probe(plain=False, prompts="2", serial=[zero, zero]), client.UNCHECKED)
        self.assertNotIn("PASS draft", self.out)

    def test_sampled_probe_requires_sampling_and_token_evidence(self):
        options = dict(plain=False, sampled=True)
        self.assertEqual(self.run_probe(**options, sampling="greedy"), client.UNCHECKED)
        options["sampling"] = "exact"
        self.assertEqual(self.run_probe(**options), client.PASS)
        self.assertEqual(self.run_probe(**options, serial=(True, "same", None)), client.UNCHECKED)
        self.assertEqual(self.run_probe(**options, serial=(True, "same", "t", 0)), client.UNCHECKED)
        self.assertEqual(self.run_probe(**options, concurrent=(True, "different")), client.FAIL)
        self.assertEqual(self.run_probe(**options, control=(None, "same")), client.UNCHECKED)

    def note_of(self, lanes):
        """The output of a fully evidence-backed probe against a server with `lanes` lanes (None: no ledger)."""
        self.assertEqual(self.run_probe(plain=False, status=None if lanes is None else {"lanes": lanes}), client.PASS)
        return self.out

    def test_the_queue_note_comes_from_the_server_s_lane_count(self):
        # One lane: the concurrent requests queued, and a PASS must say so rather than claim batching was exercised.
        self.assertIn("(server lanes 1: the requests queued, batching not exercised)", self.note_of(1))
        self.assertIn("(server lanes 8)", self.note_of(8))
        self.assertNotIn("queued", self.note_of(8))

    def test_an_unreadable_lane_count_is_said_not_assumed(self):
        # A keyed server that refuses its ledger hides the lane count: the note names that, not "1" and not silence.
        note = self.note_of(None)
        self.assertIn("(server lane count unknown: whether the requests queued is not verified)", note)
        self.assertNotIn("batching not exercised", note)
        plain = self.run_probe(status=None)  # --plain keeps its own queue note honest the same way
        self.assertEqual(plain, client.PASS)
        self.assertIn("lane count unknown", self.out)
        self.run_probe()  # one lane, as before: the plain note still says the requests queued
        self.assertIn("(requests queued, batching not exercised)", self.out)

    def test_without_the_strict_flag_the_probe_reads_no_ledger_and_no_cache_budget(self):
        with (patch.object(client, "settled_load", side_effect=AssertionError("strict-only")),
              patch.object(cache_parity, "funded", side_effect=AssertionError("strict-only")),
              contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(self.run_probe(plain=False), client.PASS)
            self.assertEqual(self.run_probe(), client.PASS)
            for flag in ("--repeats", "--orders"):
                with patch.object(sys, "argv", ["exact.py", flag, "3"]), self.assertRaises(SystemExit) as stopped:
                    exact.main()
                self.assertEqual(stopped.exception.code, 2)


class OverlapTest(unittest.TestCase):
    """--require-overlap against a scripted loopback server. The fake answers each request from its way (serial,
    nodraft, conc), pass and prompt; while a request is in flight it reads the ledger once through the tool's own
    sampler, as the timed monitor does, so the overlap evidence is scripted rather than raced."""

    def run_strict(self, *, plain=False, sampled=False, prompts="2", lengths="", argv=(), lanes=2, funded=0, idle=True,
                   api_url="http://127.0.0.1:8888", behave=None, reading=None):
        n = int(prompts) * (len(lengths.split(",")) if lengths else 1)     # prompts in all: one per question and length
        calls, inflight, lock, contents, order = [], [0], threading.Lock(), {}, []
        monitor = qualification.LaneSamples()
        together = threading.Barrier(n, timeout=5)

        def words(text):
            return len(text.split())

        def post_json(path, body, timeout):
            if path != "/tokenize":
                raise AssertionError(path)
            count = words(body["messages"][-1]["content"] if "messages" in body else body["prompt"])
            return {"count": count + (8 if "messages" in body else 0)}

        def load_status(timeout=30):
            if reading:
                return reading(calls[-1][0] if calls else "before")
            with lock:
                return {"lanes": lanes, "running": min(inflight[0], lanes), "waiting": max(0, inflight[0] - lanes)}

        def chat(messages, **kw):
            content = messages[0]["content"]
            control = kw.get("draft") is False
            way = ("nodraft" if control else "serial") if threading.current_thread() is threading.main_thread() else "conc"
            with lock:
                k = sum(1 for w, _, _ in calls if w == way) // n
                if way == "serial" and k == 0:             # the first pass names every prompt, in order
                    order.append(content)
                i = order.index(content) if len(order) == n else len(order) - 1
                calls.append((way, k, i))
                if (way, k) == ("serial", 0):
                    contents[i] = content
            if way == "conc":                             # every request of the group is in flight at one reading
                with lock:
                    inflight[0] += 1
                monitor.sample()
                together.wait()
                with lock:
                    inflight[0] -= 1
            else:
                with lock:
                    inflight[0] += 1
                monitor.sample()
                with lock:
                    inflight[0] -= 1
            r = client.Reply()
            r.content, r.finish_reason = f"answer {i}", "stop"
            r.usage = {"prompt_tokens": 8 + words(content), "completion_tokens": 12,
                       "prompt_tokens_details": {"cached_tokens": 0}}
            drafted = not (control or plain)             # a plain server drafts nothing, whichever way asks
            r.tensorfold = {"drafts": drafted, "token_sha": f"{'ab' * 12 if i == 0 else 'cd' * 12}",
                            "sampling": "exact" if sampled else "greedy"}
            r.speculative = {"accepted": 3 if drafted else 0}
            if behave:
                behave(way, k, i, r)
            return r

        args = (["exact.py", "--require-overlap", "--prompts", prompts, *argv] + (["--plain"] if plain else [])
                + (["--sampled"] if sampled else []) + (["--lengths", lengths] if lengths else []))
        idle_ledger = {"lanes": lanes, "running": 0 if idle else 1, "waiting": 0, "http_active": {"chat_completions": 0}}
        captured = io.StringIO()
        self.calls = calls
        with (patch.object(sys, "argv", args), patch.object(client, "API_URL", api_url),
              patch.object(client, "chat", side_effect=chat), patch.object(client, "post_json", side_effect=post_json),
              patch.object(client, "model_id", return_value="test-model"),
              patch.object(client, "load_status", side_effect=load_status),
              patch.object(client, "settled_load", return_value=idle_ledger),
              patch.object(cache_parity, "funded", return_value=funded),
              patch.object(qualification, "LaneSamples", return_value=monitor),
              patch.object(qualification, "LANE_SAMPLE_S", 60),
              patch.object(exact, "ORDER_STAGGER_S", 0, create=True), patch.object(exact, "IDLE_WAIT_S", 0.05, create=True),
              contextlib.redirect_stdout(captured)):
            code = exact.main()
        self.out, self.calls, self.contents = captured.getvalue(), calls, order
        return code

    def line(self, prefix):
        return next((l for l in self.out.splitlines() if l.startswith(prefix)), "")

    def test_strict_pass_needs_repeats_controls_counts_and_seen_overlap(self):
        self.assertEqual(self.run_strict(), client.PASS)
        self.assertEqual(sorted({(w, k) for w, k, _ in self.calls}),
                         [("conc", k) for k in range(3)] + [("nodraft", k) for k in range(2)] + [("serial", k) for k in range(2)])
        self.assertEqual(len(self.calls), 14)
        self.assertIn("PASS parity: every reply equals the first serial pass", self.line("PASS parity:"))
        self.assertIn("2 serial passes, one request at a time", self.line("PASS repeats:"))
        self.assertIn("PASS overlap: 3 concurrent groups (listed, reversed, listed), 2 of 2 lanes busy at once in each",
                      self.line("PASS overlap:"))     # two prompts have two start orders; the third group repeats one
        self.assertIn("0 cached prompt tokens on every reply (14)", self.line("PASS cache:"))
        self.assertIn("PASS sampling: greedy on every reply (14)", self.line("PASS sampling:"))
        self.assertIn("PASS counts: prompt and completion tokens agree on every reply (14)", self.line("PASS counts:"))
        self.assertIn("PASS drafts: on for 10 drafted replies (30 drafts accepted), off for 4 \"draft\": false replies",
                      self.line("PASS drafts:"))
        self.assertNotIn("batching", self.out.replace("one shared CUDA batch", ""))
        self.assertIn("it does not show that the engine ran them in one CUDA batch", self.out)
        self.assertEqual(self.out.splitlines()[-1], "exact: PASS")
        self.assertNotIn("CUDA batch", self.out.replace("it does not show that the engine ran them in one CUDA batch", ""))
        self.assertNotIn("shared", self.out)                 # never a claim of one shared batch, only of lanes held together
        self.assertEqual(self.run_strict(prompts="3"), client.PASS)   # three prompts: listed, reversed, rotated
        self.assertIn("PASS overlap: 3 concurrent groups (listed, reversed, rotate 1), 2 of 2 lanes busy at once in each",
                      self.line("PASS overlap:"))
        self.assertEqual(len(self.calls), 3 * (2 + 2 + 3))

    def test_strict_plain_and_sampled_variants(self):
        self.assertEqual(self.run_strict(plain=True), client.PASS)
        self.assertEqual(sorted({w for w, _, _ in self.calls}), ["conc", "serial"])
        self.assertIn("PASS drafts: off for every reply (10)", self.line("PASS drafts:"))
        self.assertEqual(self.run_strict(sampled=True), client.PASS)
        self.assertIn("PASS sampling: exact on every reply (14)", self.line("PASS sampling:"))
        self.assertEqual(self.run_strict(sampled=True, argv=["--repeats", "3", "--orders", "2"]), client.PASS)
        self.assertEqual(len(self.calls), 2 * (3 + 3 + 2))            # 2 prompts: 3 serial, 3 control, 2 concurrent passes
        self.assertIn("PASS repeats: 3 serial passes, one request at a time", self.out)
        self.assertIn("PASS overlap: 2 concurrent groups (listed, reversed)", self.out)

        def drafted_anyway(w, k, i, r):                  # --plain on a server that drafted one reply anyway
            if (w, k, i) == ("conc", 0, 1):
                r.tensorfold["drafts"], r.speculative["accepted"] = True, 2
        self.assertEqual(self.run_strict(plain=True, behave=drafted_anyway), client.FAIL)
        self.assertIn("FAIL drafts: conc group 1 the server reports drafting on", self.line("FAIL drafts:"))
        def unsaid_flag(w, k, i, r):
            del r.tensorfold["drafts"]
        self.assertEqual(self.run_strict(plain=True, behave=unsaid_flag), client.UNCHECKED)
        self.assertIn("UNCHECKED drafts: serial pass 1 the server did not confirm drafting was off for every reply",
                      self.out)

    def test_strict_requires_the_sampling_the_requests_asked_for(self):
        for sampled, wrong, code in ((True, "greedy", client.FAIL), (False, "exact", client.FAIL)):
            def mislabeled(w, k, i, r, wrong=wrong):
                if (w, k, i) == ("conc", 1, 0):
                    r.tensorfold["sampling"] = wrong
            self.assertEqual(self.run_strict(sampled=sampled, behave=mislabeled), code)
            asked = "exact" if sampled else "greedy"
            self.assertIn(f"FAIL sampling: conc group 2 prompt 1 reports {wrong!r}, asked {asked}", self.line("FAIL sampling:"))
        for sampled, label in ((True, None), (True, "seeded"), (False, None)):
            def unsaid(w, k, i, r, label=label):
                if (w, k, i) == ("serial", 1, 1):        # an unknown label is a gap, like a missing one
                    r.tensorfold["sampling"] = label
            self.assertEqual(self.run_strict(sampled=sampled, behave=unsaid), client.UNCHECKED)
            detail = "does not report how it sampled" if label is None else f"reports {label!r}, asked"
            self.assertIn(f"UNCHECKED sampling: serial pass 2 prompt 2 {detail}", self.out)
            self.assertNotIn("FAIL sampling", self.out)

    def test_strict_fails_on_a_cached_token_and_unchecks_an_unreported_count(self):
        def warm(w, k, i, r):
            if (w, k, i) == ("conc", 2, 1):
                r.usage["prompt_tokens_details"]["cached_tokens"] = 412
        self.assertEqual(self.run_strict(behave=warm), client.FAIL)
        self.assertIn("FAIL cache: conc group 3 prompt 2 reused 412 cached prompt tokens", self.line("FAIL cache:"))
        self.assertEqual(self.run_strict(behave=lambda w, k, i, r: r.usage.pop("prompt_tokens_details")), client.UNCHECKED)
        self.assertIn("UNCHECKED cache: serial pass 1 prompt 1 reports no cached-token count", self.line("UNCHECKED cache:"))
        for funded in (1 << 30, None):                    # a server with a cache, or one that does not name its budget
            with self.assertRaisesRegex(client.ApiError, "prompt cache off"):
                self.run_strict(funded=funded)

    def test_strict_fails_when_a_repeat_or_a_concurrent_reply_moves(self):
        def drift(w, k, i, r):
            if (w, k, i) == ("serial", 1, 1):
                r.content = "another answer"
        self.assertEqual(self.run_strict(behave=drift), client.FAIL)
        self.assertIn("FAIL parity: serial pass 2 prompt 2 differs from the first serial pass (text", self.line("FAIL parity:"))
        self.assertNotIn("another answer", self.out)  # report hashes, not reply bodies
        def other_tokens(w, k, i, r):
            if (w, k, i) == ("conc", 2, 0):
                r.tensorfold["token_sha"], r.finish_reason = "other", "length"
        self.assertEqual(self.run_strict(behave=other_tokens), client.FAIL)
        self.assertIn("FAIL parity: conc group 3 prompt 1", self.out)
        self.assertIn("FAIL tokens:", self.out)
        def shorter(w, k, i, r):
            if (w, k, i) == ("nodraft", 0, 0):
                r.usage["completion_tokens"] = 11
        self.assertEqual(self.run_strict(behave=shorter), client.FAIL)
        self.assertIn("completion tokens 12/11", self.line("FAIL parity:"))
        self.assertNotIn("PASS counts:", self.out)
        def uncounted(w, k, i, r):
            if (w, k, i) == ("conc", 0, 0):
                r.usage.pop("completion_tokens")
        self.assertEqual(self.run_strict(behave=uncounted), client.UNCHECKED)
        self.assertIn("UNCHECKED counts: conc group 1 prompt 1 reports no completion token count", self.line("UNCHECKED counts:"))
        for invalid in (0, -1, True, "12"):
            self.assertEqual(self.run_strict(behave=lambda w, k, i, r, v=invalid: r.usage.update(completion_tokens=v)),
                             client.FAIL)
            self.assertIn("invalid completion token count", self.line("FAIL counts:"))

        def unprompted(w, k, i, r):                       # the server gives no prompt token count at all
            r.usage.pop("prompt_tokens")
        self.assertEqual(self.run_strict(behave=unprompted), client.UNCHECKED)
        self.assertIn("UNCHECKED counts: serial pass 1 prompt 1 reports no prompt token count", self.out)
        self.assertNotIn("FAIL counts", self.out)

    def test_strict_needs_a_well_formed_token_hash_on_every_reply(self):
        for bad in ("t0", "zz" * 12, 42):
            def malformed(w, k, i, r, bad=bad):
                if (w, k, i) == ("conc", 0, 1):
                    r.tensorfold["token_sha"] = bad
            self.assertEqual(self.run_strict(behave=malformed), client.FAIL)
            self.assertIn("FAIL tokens: conc group 1 prompt 2 reports a malformed token hash", self.out)
        def none(w, k, i, r):
            if (w, k, i) == ("nodraft", 1, 0):
                r.tensorfold["token_sha"] = " "
        self.assertEqual(self.run_strict(behave=none), client.UNCHECKED)   # judge_draft says so too, under drafts
        self.assertIn("UNCHECKED tokens: nodraft pass 2 prompt 1 has no token hash", self.out)

    def test_strict_repeats_and_orders_validate_before_any_request(self):
        for argv in (["--repeats", "1"], ["--orders", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), patch.object(
                    client, "chat", side_effect=AssertionError("must not send")) as sent, self.assertRaises(SystemExit) as stopped:
                self.run_strict(argv=argv)
            self.assertEqual(stopped.exception.code, 2)
            sent.assert_not_called()

    def test_strict_overlap_passes_only_on_a_reading_inside_each_group(self):
        self.assertEqual(self.run_strict(reading=lambda way: {"lanes": 2, "running": 1, "waiting": 1}), client.UNCHECKED)
        self.assertIn("UNCHECKED overlap (group 1, listed): 1 request seen running at once", self.out)

        def refused(way):
            raise client.ApiError("/v1/load answered HTTP 401: private-marker")
        self.assertEqual(self.run_strict(reading=refused), client.UNCHECKED)
        self.assertIn("UNCHECKED overlap (group 2, reversed): no valid /v1/load reading fell inside the group", self.out)
        self.assertIn("UNCHECKED repeats: serial pass 1 prompt 1 no valid /v1/load reading fell inside it", self.out)
        self.assertNotIn("private-marker", self.out)
        self.assertEqual(self.run_strict(lanes=1), client.UNCHECKED)
        self.assertIn("UNCHECKED overlap (group 1, listed): server lanes 1: the requests queued, batching was not exercised",
                      self.out)
        self.assertEqual(self.run_strict(prompts="1"), client.UNCHECKED)
        self.assertIn("UNCHECKED overlap (group 1, listed): 1 prompt: no second request to overlap", self.out)
        self.assertEqual(self.line("PASS overlap:"), "")
        self.assertNotIn("the ledger shows requests holding lanes together", self.out)   # nothing was shown
        # One group without a reading leaves the others passed and the whole probe unchecked.
        seen = []
        def quiet(way):
            seen.append(way)
            second_group = way == "conc" and 2 < len([w for w in seen if w == "conc"]) <= 4
            return {} if second_group else {"lanes": 2, "running": 2 if way == "conc" else 1, "waiting": 0}
        self.assertEqual(self.run_strict(reading=quiet), client.UNCHECKED)
        self.assertIn("PASS overlap (group 1, listed): 2 of 2 lanes busy at once", self.out)
        self.assertIn("UNCHECKED overlap (group 2, reversed): no valid /v1/load reading", self.out)
        self.assertEqual(self.line("PASS overlap:"), "")

    def test_strict_rejects_a_ledger_that_contradicts_its_lanes_or_a_serial_control(self):
        def busy(way):
            if way == "conc":                           # more requests running than the server has lanes
                return {"lanes": 2, "running": 3, "waiting": 0}
            return {"lanes": 2, "running": 2 if way == "nodraft" else 1, "waiting": 0}
        self.assertEqual(self.run_strict(reading=busy), client.FAIL)
        self.assertIn("FAIL overlap (group 1, listed): 3 requests ran at once on a 2-lane server, contradicting its lane ledger",
                      self.out)
        self.assertIn("FAIL repeats: nodraft pass 1 prompt 1 2 requests ran at once during a one-at-a-time pass: "
                      "the server was not dedicated", self.line("FAIL repeats:"))

    def test_strict_does_not_count_outside_clients_as_overlap(self):
        def traffic(way):
            return {"lanes": 4, "running": 3 if way == "conc" else 1, "waiting": 0}
        self.assertEqual(self.run_strict(lanes=4, reading=traffic), client.FAIL)

    def test_strict_rejects_a_remote_server_before_tokenization(self):
        with (patch.object(client, "model_id", side_effect=AssertionError("network")),
              patch.object(sys, "argv", ["exact.py", "--require-overlap", "--lengths", "4096"]),
              patch.object(client, "API_URL", "https://example.org"), self.assertRaises(client.ApiError)):
            exact.main()

    def test_strict_needs_a_dedicated_idle_loopback_server_and_every_reply(self):
        with self.assertRaisesRegex(client.ApiError, "not idle"):
            self.run_strict(idle=False)
        with self.assertRaisesRegex(client.ApiError, "loopback"):
            self.run_strict(api_url="http://spark.example:8888")

        def refuse(w, k, i, r):
            if (w, k, i) == ("conc", 1, 0):
                raise client.ApiError("/v1/chat/completions answered HTTP 500")
        with self.assertRaisesRegex(client.ApiError, "a concurrent request failed"):
            self.run_strict(behave=refuse)
        self.assertEqual(self.calls[-1][0], "conc")      # the group stopped there: no further pass was sent
        for argv in (["--repeats", "1"], ["--orders", "0"], ["--lengths", "4096", "--pad", "100"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                self.run_strict(argv=argv)
            self.assertEqual(stopped.exception.code, 2)

    def test_each_concurrent_group_starts_in_another_order(self):
        self.assertEqual(exact.start_orders(3, 5), [("listed", (0, 1, 2)), ("reversed", (2, 1, 0)), ("rotate 1", (1, 2, 0)),
                                                    ("rotate 2", (2, 0, 1)), ("listed", (0, 1, 2))])
        self.assertEqual(exact.start_orders(2, 3), [("listed", (0, 1)), ("reversed", (1, 0)), ("listed", (0, 1))])
        self.assertEqual(exact.start_orders(1, 2), [("listed", (0,)), ("listed", (0,))])

    def test_lengths_build_each_question_to_an_exact_token_count_with_its_own_prose(self):
        # Strict: every prompt is sent at exactly its count (the fake's /tokenize and prompt_tokens agree by words),
        # each question once per count, with an opening sentence of its own.
        self.assertEqual(self.run_strict(lengths="8193,4096"), client.PASS)
        self.assertEqual(sorted({(i, self.calls.count(("serial", 0, i))) for _, _, i in self.calls}),
                         [(i, 1) for i in range(4)])
        prompts = self.contents
        self.assertEqual([len(c.split()) + 8 for c in prompts], [4096, 4096, 8193, 8193])
        self.assertEqual(len({c.split(". ")[0] for c in prompts}), 4)
        self.assertTrue(all(c.endswith(q) for c, q in zip(prompts, exact.PROMPTS[:2] * 2)))

        def miscount(way, k, i, r):
            if i == 2:                                   # the server counts one prompt other than /tokenize did
                r.usage["prompt_tokens"] = 8194
        self.assertEqual(self.run_strict(lengths="8193,4096", behave=miscount), client.FAIL)
        self.assertIn("FAIL counts: serial pass 1 prompt 3 the server counted 8194 prompt tokens, asked 8193",
                      self.out)

        sent = []                                       # and without the strict flag, --lengths only builds prompts
        with (patch.object(sys, "argv", ["exact.py", "--prompts", "2", "--lengths", "8193,4096", "--plain"]),
              patch.object(client, "chat", side_effect=lambda m, **kw: sent.append(m[0]["content"]) or reply_ok()),
              patch.object(client, "post_json", side_effect=lambda path, body, timeout: {
                  "count": len((body["messages"][-1]["content"] if "messages" in body else body["prompt"]).split())
                  + (8 if "messages" in body else 0)}),
              patch.object(client, "model_id", return_value="m"),
              patch.object(client, "load_status", side_effect=client.ApiError("no ledger")),
              contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(exact.main(), client.PASS)
        self.assertIn("prompts of exact token counts: [4096, 4096, 8193, 8193]", out.getvalue())
        self.assertEqual(sorted(set(sent)), sorted(prompts))           # the same four prompts, serial and concurrent
        self.assertEqual(len(sent), 8)
        for bad in ("4k", "4096,abc", "0,4096"):          # whole token counts only, each positive
            with (patch.object(sys, "argv", ["exact.py", "--lengths", bad]),
                  patch.object(client, "model_id", return_value="m"), self.assertRaises(client.ApiError)):
                exact.main()
        with (patch.object(sys, "argv", ["exact.py", "--lengths", "12"]),          # the bare question needs more
              patch.object(client, "model_id", return_value="m"),
              patch.object(client, "post_json", side_effect=lambda path, body, timeout: {"count": len(
                  (body["messages"][-1]["content"] if "messages" in body else body["prompt"]).split())
                  + (8 if "messages" in body else 0)}), self.assertRaisesRegex(
                  client.ApiError, r"--lengths 12 is below the \d+ tokens of the shortest chat prompt")):
            exact.main()
