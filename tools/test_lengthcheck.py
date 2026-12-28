"""tools/lengthcheck.py's default prompt lengths: the engine's cuts, and the QSA index's dense-to-sparse row.

The dense-to-sparse transition is where the first prompt row selects its keys instead of reading them all: a row whose
key count `end` has `end / ratio > top` blocks is sparse (fn_qsa_select_cl: `complete <= top` leaves it dense), so
with top 512 and ratio 4 the rows up to 2,051 keys are dense and the 2,052nd is the first sparse one.
"""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import client
import lengthcheck


def reply(content, prompt_tokens, drafts, token_sha="sha"):
    r = client.Reply()
    r.content, r.finish_reason = content, "stop"
    r.usage = {"prompt_tokens": prompt_tokens, "completion_tokens": 2}
    r.tensorfold = {"drafts": drafts, "token_sha": token_sha}
    r.speculative = {"accepted": 3 if drafts else 0}
    return r


class SparseTransitionTest(unittest.TestCase):
    def run_check(self, argv=(), bad_at=()):
        asked = []

        def post_json(path, body, timeout=3600):
            text = body["messages"][-1]["content"]
            return {"count": 8 + text.count(lengthcheck.PAD)}

        def chat(messages, **kw):
            text = messages[-1]["content"]
            n = 8 + text.count(lengthcheck.PAD)
            asked.append((n, kw.get("draft")))
            control = kw.get("draft") is False
            if n in bad_at and control:                     # only the draft-off reply goes wrong
                return reply("No", n, False, token_sha="other")
            return reply("OK", n, not control)

        out = io.StringIO()
        with (patch.object(sys, "argv", ["lengthcheck.py", *argv]), patch.object(client, "chat", side_effect=chat),
              patch.object(client, "post_json", side_effect=post_json), patch.object(client, "model_id", return_value="m"),
              contextlib.redirect_stdout(out)):
            code = lengthcheck.main()
        return code, out.getvalue(), asked

    def test_default_edges_straddle_the_first_sparse_row(self):
        # The engine's oracle (contract_qsa_ref.zig: top 512, ratio 4) makes the row after 512 whole blocks sparse.
        code, out, asked = self.run_check()
        self.assertEqual(code, client.PASS, out)
        lengths = {n for n, _ in asked}
        self.assertLessEqual({2051, 2052, 2053}, lengths)
        for n in (2051, 2052, 2053):                        # each side of the transition, with drafts on and off
            self.assertEqual(sorted(str(d) for m, d in asked if m == n), ["False", "None"])
        self.assertIn("2052", out.splitlines()[-1])

    def test_a_reply_that_breaks_at_the_transition_fails_and_names_it(self):
        code, out, _ = self.run_check(bad_at=(2052,))
        self.assertEqual(code, client.FAIL, out)
        failed = [line for line in out.splitlines() if line.startswith("FAIL")]
        self.assertEqual(len(failed), 1, out)
        self.assertIn("FAIL 2052 prompt tokens", failed[0])
        self.assertIn("differs from the draft-off reply", failed[0])


if __name__ == "__main__":
    unittest.main()
