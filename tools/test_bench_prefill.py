"""Offline edge cases for the prefill benchmark, with no configured endpoint contacted."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import random
import threading
import unittest
from unittest.mock import patch

import bench_prefill as bench
import client


def choice(index, code, **message_fields):
    return {"index": index, "finish_reason": "stop", "message": {
        "role": "assistant", "content": f"The requested code is {code}. Reference check complete.", **message_fields,
    }}


class ChoiceTests(unittest.TestCase):
    def test_gateway_measurements_never_stage_at_the_client_or_change_the_paired_inputs(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        control, automatic = bench.cases_for("gateway", random.Random(71), entries, prefix_size="2k")
        reference = bench.cases_for("staged", random.Random(71), entries, prefix_size="2k")[0]
        self.assertEqual(control.jobs, reference.jobs)
        self.assertEqual(automatic.jobs, reference.jobs)
        self.assertFalse(any(c.staged or c.stagger_s for c in (control, automatic)))
        different = bench.cases_for("gateway", random.Random(71), entries, prefix_size="2k", unrelated=True)
        self.assertEqual(different[0].jobs, different[1].jobs)
        self.assertNotEqual(different[0].jobs[0].messages[0], different[0].jobs[1].messages[0])
        self.assertEqual([(j.seed, j.messages[-1]) for j in control.jobs],
                         [(j.seed, j.messages[-1]) for j in different[0].jobs])

    def test_separate_requests_match_native_choice_seeds_and_share_one_prompt(self):
        entries = [('case', '201456789', '213456789')] * 4
        shared, separate = bench.cases_for("choices", random.Random(71), entries)
        self.assertEqual([j.seed for j in separate.jobs], [shared.jobs[0].seed + i for i in range(4)])
        self.assertTrue(all(j.messages == shared.jobs[0].messages for j in separate.jobs))

    def test_duplicate_choice_index_cannot_replace_missing_choice(self):
        with self.assertRaises(client.ApiError):
            bench.parse_choices({"choices": [choice(0, "201456789"), choice(0, "201456789")]}, 2)

    def test_unexpected_auxiliary_output_does_not_pass(self):
        choices = bench.parse_choices({"choices": [choice(0, "201456789", reasoning_content="hidden")]}, 1)
        self.assertFalse(bench.grade(choices[0], "201456789", set())["correct"])

    def test_unordered_choices_are_graded_independently_without_retaining_text(self):
        raw = {"choices": [choice(1, "209876543"), choice(0, "201456789")]}
        answers = bench.parse_choices(raw, 2)
        self.assertEqual([bench.grade(value, "201456789", set()) for value in answers], [
            {"index": 0, "finish_reason": "stop", "correct": True, "cross_talk": False},
            {"index": 1, "finish_reason": "stop", "correct": False, "cross_talk": False},
        ])

    def test_reply_with_own_and_another_lanes_code_still_flags_cross_talk(self):
        raw = {"choices": [choice(0, "201456789", content=(
            "The requested code is 201456789. Reference check complete. Other lane: 209876543."
        ))]}
        result = bench.grade(bench.parse_choices(raw, 1)[0], "201456789", {"201456789", "209876543"})
        self.assertFalse(result["correct"])
        self.assertTrue(result["cross_talk"])


class UsageTests(unittest.TestCase):
    def test_missing_cache_count_is_not_a_reported_zero(self):
        usage = {"prompt_tokens": 8100, "completion_tokens": 42, "total_tokens": 8142}
        self.assertIsNone(bench.exact_usage(usage)["cached_tokens"])
        usage["prompt_tokens_details"] = {"cached_tokens": 0}
        self.assertEqual(bench.exact_usage(usage)["cached_tokens"], 0)

    def test_invalid_usage_is_not_reported_as_exact(self):
        for changes in ({"prompt_tokens": True}, {"total_tokens": 8143}, {"completion_tokens": None},
                        {"prompt_tokens_details": {"cached_tokens": 8101}}):
            with self.subTest(changes=changes), self.assertRaises(client.ApiError):
                bench.exact_usage({"prompt_tokens": 8100, "completion_tokens": 42, "total_tokens": 8142, **changes})


class ProbeTests(unittest.TestCase):
    def test_dont_certify_a_bypassed_or_timed_out_gateway_as_staging(self):
        for counts in (dict(leaders=0, followers=0, wait_timeouts=0),
                       dict(leaders=4, followers=0, wait_timeouts=0),
                       dict(leaders=1, followers=2, wait_timeouts=0),
                       dict(leaders=1, followers=3, wait_timeouts=1)):
            with self.subTest(counts=counts), self.assertRaises(client.ApiError):
                bench.check_staging(counts, 4, isolated=False)
        with self.assertRaises(client.ApiError):
            bench.check_staging(dict(leaders=1, followers=3, wait_timeouts=0), 4, isolated=True)

    def test_model_advertising_too_few_lanes_cannot_pass_preflight(self):
        replies = {"/health": {"status": "ok"}, "/v1/models": {
            "data": [{"id": "model-demo", "flare": {"max_concurrency": 2}}],
        }, "/metrics?format=json": {"active": 0, "pending": 0}}
        with patch.dict("os.environ", {"MODEL": "model-demo"}), patch.object(
            client, "get_json", side_effect=lambda path, *_: replies[path]
        ), self.assertRaisesRegex(client.ApiError, "2 lanes"):
            bench.preflight(4)

    def test_explicit_oversubscription_preserves_the_real_lane_count(self):
        replies = {"/health": {"status": "ok"}, "/v1/models": {
            "data": [{"id": "model-demo", "flare": {"max_concurrency": 8}}],
        }, "/metrics?format=json": {"active": 0, "pending": 0}}
        with patch.dict("os.environ", {"MODEL": "model-demo"}), patch.object(
            client, "get_json", side_effect=lambda path, *_: replies[path]
        ), patch.object(client, "response_bytes", return_value=b'flare_graph_launches_total{kind="prefill"} 2'):
            self.assertEqual(bench.preflight(12, allow_queue=True), ("model-demo", 8))

    def test_calibration_refuses_prompt_reuse(self):
        result = client.Reply()
        result.usage = {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 64}}
        with patch.object(client, "chat", return_value=result), self.assertRaisesRegex(client.ApiError, "cold"):
            bench.calibrate()

    def test_busy_native_runtime_cannot_start_a_burst(self):
        snapshot = {"active": 0, "pending": 1, "sleep": {"is_sleeping": False}, "prefill_tokens": 8000}
        with patch.object(client, "get_json", return_value=snapshot), self.assertRaisesRegex(client.ApiError, "dedicated idle"):
            bench.require_idle()

    def test_template_expanded_short_prompt_must_not_exceed_budget(self):
        message = {"role": "user", "content": "What is the code?"}
        arm = bench.Case("short_simultaneous", (bench.Job([message], "201456789", 1),))
        with patch.object(client, "post_json", return_value={"count": 129}), self.assertRaises(client.ApiError):
            bench.size_jobs("short", [arm], "model-demo")


class CacheDiagnosticsTests(unittest.TestCase):
    def test_tokenization_locates_the_whole_system_after_the_template(self):
        system = 'Fictional archive. Long synthetic text.'
        job = bench.Job([{'role': 'system', 'content': system}, {'role': 'user', 'content': 'Question'}],
                        '201456789', 11)
        raw = list(range(10, 1810))

        def tokenize(path, body, timeout):
            if 'prompt' in body:
                self.assertFalse(body['add_special_tokens'])
                self.assertEqual(body['prompt'], system)
                tokens = raw
            elif body['messages'] == job.messages:
                tokens = [1, 2, 3, *raw, 4, 5, 6, 7]
            else:
                tokens = [1, 2, 3, 99, 98, 4, 5, 6, 7]
            return {'count': len(tokens), 'tokens': tokens}

        with patch.object(client, 'post_json', side_effect=tokenize):
            sizes = bench.size_jobs('staged', [bench.Case('all_at_once', (job,))], 'demo', prefix_size='2k')
        size = sizes[id(job.messages)]
        self.assertEqual(size['tokenize_system_tokens'], 1800)
        self.assertEqual(size['template_prefix_tokens'], 3)
        self.assertEqual(size['system_prefix_end_tokens'], 1803)

    def test_unknown_rendered_boundary_does_not_prevent_existing_benchmark_modes(self):
        job = bench.Job([{'role': 'system', 'content': 'Synthetic archive.'}, {'role': 'user', 'content': 'Question'}],
                        '201456789', 11)
        with patch.object(client, 'post_json', side_effect=[{'count': 1800}, {'count': 1814}]):
            size = bench.size_jobs('staged', [bench.Case('all_at_once', (job,))], 'demo', prefix_size='2k')
        row = size[id(job.messages)]
        self.assertEqual(row['tokenize_prompt_tokens'], 1814)
        self.assertIsNone(row['system_prefix_end_tokens'])
        row['usage'] = {'cached_tokens': 1800}
        self.assertEqual(bench._cache_coverage([row, row], separate_salts=False)['counts']['unavailable'], 1)

    def test_gateway_coverage_uses_the_requests_actually_released_by_the_gate(self):
        def row(lane, cached):
            return {'lane': lane, 'sampling_seed': 30 + lane, 'system_sha256': 'shared', 'template_prefix_tokens': 3,
                    'system_prefix_end_tokens': 10, 'usage': {'cached_tokens': cached}}

        # Two waves formed at the gateway, with two gate leaders. Only lane 2 waited;
        # lane 1's independently reused prefix must not be counted as a follower's hit.
        rows = [row(0, 0), row(1, 12), row(2, 3)]
        coverage = bench._cache_coverage(rows, separate_salts=False, gateway_followers={32})
        self.assertEqual((coverage['followers'], coverage['counts']['full_system'],
                          coverage['counts']['template_only'], coverage['full_system_fraction']), (1, 0, 1, 0.0))
        self.assertEqual(coverage['follower_selection'], 'gateway_gate')
        self.assertIsNone(bench._cache_coverage(rows, separate_salts=False,
                                               gateway_followers=set())['full_system_fraction'])

    def test_gateway_observer_records_followers_not_prior_wave_leaders(self):
        with patch.object(client, 'endpoint', return_value='http://127.0.0.1:12345'), bench.gateway_pair(8) as relays:
            stages = relays['gateway_staged']._prefix_stages
            body = {'model': 'demo', 'cache_salt': 'wave', 'stream': True,
                    'chat_template_kwargs': {'enable_thinking': False}, 'stream_options': {'include_usage': True},
                    'messages': [{'role': 'system', 'content': 'Shared system.'}, {'role': 'user', 'content': 'One'}]}
            gate = stages.key(dict(body, seed=31), None, 12345)
            wave, leader = stages.arrive(gate)
            self.assertTrue(leader)
            gate = stages.key(dict(body, seed=32), None, 12345)
            joined, leader = stages.arrive(gate)
            self.assertIs(joined, wave)
            self.assertFalse(leader)
            wave.release()
            gate = stages.key(dict(body, seed=33), None, 12345)
            next_wave, leader = stages.arrive(gate)
            self.assertTrue(leader)
            next_wave.release()
            self.assertEqual(stages.take_followers(), {32})
            self.assertEqual(stages.take_followers(), set())

    def test_excerpted_cache_usage_does_not_cover_the_system_and_missing_is_not_zero(self):
        def row(cached, fingerprint='shared'):
            return {'system_sha256': fingerprint, 'template_prefix_tokens': 3, 'system_prefix_end_tokens': 1803,
                    'usage': {'cached_tokens': cached}}

        rows = [row(1803), row(0), row(3), row(1800), row(1803), row(None)]
        wave = bench._cache_coverage(rows, separate_salts=False)
        self.assertEqual(wave['followers'], 5)
        self.assertEqual(wave['counts'], dict(cold=1, template_only=1, partial_system=1, full_system=1,
                                             nonshared=0, unavailable=1))
        self.assertIsNone(wave['full_system_fraction'])
        self.assertEqual(bench._cache_coverage(rows[:-1], separate_salts=False)['full_system_fraction'], 0.25)
        unrelated = bench._cache_coverage([row(0), row(1803, 'different')], separate_salts=False)
        self.assertEqual((unrelated['counts']['nonshared'], unrelated['full_system_fraction']), (1, 0))
        isolated = bench._cache_coverage([row(0), row(0)], separate_salts=True)
        self.assertEqual((isolated['counts']['cold'], isolated['full_system_fraction']), (1, 0))
        self.assertIsNone(bench._cache_coverage([{'usage': {'cached_tokens': 0}}], separate_salts=False))

    def test_native_counters_keep_real_zero_separate_from_absent_and_reset(self):
        def snapshot(metrics):
            with patch.object(client, 'get_json', return_value={'active': 0, 'pending': 0, 'reused_tokens': 10}), \
                    patch.object(client, 'response_bytes', return_value=metrics):
                return bench.require_idle()

        before = snapshot(b'flare_cache_hits_total 5\nflare_cache_misses_total 6\n'
                          b'flare_sampling_parameter_clamped_total{parameter="temperature"} 0\n'
                          b'flare_checkpoint_captures_total{role="message"} 30\n'
                          b'flare_checkpoint_shared_prefix_skip_storage_total 5\n'
                          b'flare_checkpoint_anchor_reservations 9\n')
        after = snapshot(b'flare_cache_hits_total 5\nflare_cache_misses_total 1\n'
                         b'flare_sampling_parameter_clamped_total{parameter="temperature"} 0\n'
                         b'flare_checkpoint_captures_total{role="message"} 32\n'
                         b'flare_checkpoint_shared_prefix_skip_storage_total 8\n'
                         b'flare_checkpoint_anchor_reservations 4\n')
        delta = bench.metric_deltas(before, after)
        self.assertEqual((delta['cache_hits'], delta['cache_misses'], delta['reused_tokens']), (0, None, 0))
        self.assertEqual((delta['sampling_clamped_temperature'], delta['sampling_clamped_top_p']), (0, None))
        self.assertEqual(delta['checkpoint_captures_message'], 2)
        self.assertEqual(delta['checkpoint_shared_prefix_skip_storage'], 3)
        self.assertIsNone(delta['checkpoint_shared_prefix_restores'])
        self.assertNotIn('checkpoint_anchor_reservations', delta)


class StreamTests(unittest.TestCase):
    def test_staged_branch_releases_at_visible_content_not_headers_or_finish(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        simultaneous, staged = bench.cases_for("staged", random.Random(71), entries, prefix_size="8k")
        self.assertEqual(staged.jobs, simultaneous.jobs)
        first, second = staged.jobs
        sizes = {id(job.messages): {'tokenize_prompt_tokens': 8145, 'system_sha256': 'shared',
                                   'template_prefix_tokens': 3, 'system_prefix_end_tokens': 8080}
                 for job in staged.jobs}
        follower = threading.Event()
        trace = []

        def frame(fields, finish=None):
            return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}

        def stream(job):
            yield from (f'data: {json.dumps(frame({"role": "assistant"}))}'.encode(), b'')
            if job is first:
                trace.append("lead content")
            else:
                trace.append("follower opened")
                follower.set()
            reply = frame({"content": bench.ANSWER.format(job.marker)})
            yield from (f'data: {json.dumps(reply)}'.encode(), b'')
            if job is first:
                self.assertTrue(follower.wait(timeout=3), "follower was deferred until the end")
                trace.append("lead finish")
            usage = {"prompt_tokens": 8145, "completion_tokens": 19, "total_tokens": 8164,
                     "prompt_tokens_details": {"cached_tokens": 0 if job is first else 8080}}
            for event in (frame({}, "stop"), {"choices": [], "usage": usage}):
                yield from (f'data: {json.dumps(event)}'.encode(), b'')
            yield from (b'data: [DONE]', b'')

        def open_chat(path, body, timeout, **kw):
            return nullcontext(stream(first if body["seed"] == first.seed else second))

        with patch.object(client, "_open", side_effect=open_chat), ThreadPoolExecutor(2) as pool:
            burst = bench.measure(pool, staged, sizes, 1, "test", "model-demo")
        self.assertEqual(trace, ["lead content", "follower opened", "lead finish"])
        a, b = burst["requests"]
        self.assertTrue(all(item["choices"][0]["correct"] for item in (a, b)))
        self.assertGreaterEqual(b["dispatch_offset_s"], a["ready_to_first_s"])
        self.assertAlmostEqual(b["ready_to_first_s"], b["dispatch_offset_s"] + b["ttft_s"])
        self.assertEqual(burst['cache_coverage']['counts']['full_system'], 1)
        self.assertEqual(burst['cache_coverage']['full_system_fraction'], 1.0)

    def test_isolation_control_rejects_a_shared_cache_hit(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        _, separate = bench.cases_for("choices", random.Random(81), entries)
        observed = []
        sizes = {id(j.messages): {'tokenize_prompt_tokens': 8145} for j in separate.jobs}

        def post(path, body, timeout):
            observed.append(body["cache_salt"])
            return {"choices": [choice(0, '201456789')],
                    "usage": {"prompt_tokens": 8145, "completion_tokens": 12, "total_tokens": 8157,
                              "prompt_tokens_details": {"cached_tokens": 8080}}}

        with patch.object(client, "post_json", side_effect=post), ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(client.ApiError, "zero reused tokens"):
                bench.measure(pool, separate, sizes, 1, "namespace", "local", separate_salts=True)
        self.assertEqual(len(set(observed)), 2)

    def test_staged_lead_transport_error_does_not_submit_or_strand_followers(self):
        entries = [('a', '201456789', '213456789'), ('b', '209876543', '221354876')]
        _, staged = bench.cases_for("staged", random.Random(83), entries)
        requests = []

        def fail(path, body, timeout, **kw):
            requests.append(body["seed"])
            raise client.ApiError("lead unavailable")

        with patch.object(client, "_open", side_effect=fail), ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(client.ApiError, "lead unavailable"):
                bench.measure(pool, staged, {}, 1, "test", "model-demo")
        self.assertEqual(requests, [staged.jobs[0].seed])

    def test_progress_usage_is_not_a_final_count(self):
        events = [
            {"choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": None}],
             "usage": {"prompt_tokens": 61, "completion_tokens": 1, "total_tokens": 62}},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": None},
        ]
        wire = [line for event in events for line in (f"data: {json.dumps(event)}".encode(), b"")]
        with patch.object(client, "_open", return_value=nullcontext([*wire, b"data: [DONE]", b""])), \
                self.assertRaisesRegex(client.ApiError, "terminal usage"):
            bench.stream_answer({})

    def test_role_and_reasoning_do_not_set_first_visible_content_time(self):
        def delta(fields, finish=None):
            return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}], "usage": None}

        usage = {"prompt_tokens": 61, "completion_tokens": 13, "total_tokens": 74}

        def wire():
            for event in (delta({"role": "assistant"}), delta({"reasoning_content": "not visible"}),
                          delta({"content": "The requested code"}), delta({}, "stop"),
                          {"choices": [], "usage": usage}):
                if "content" in (event["choices"][0]["delta"] if event["choices"] else {}):
                    self.assertEqual(release, [])
                yield f"data: {json.dumps(event)}".encode()
                yield b""
            yield b"data: [DONE]"
            yield b""

        with patch.object(client, "_open", return_value=nullcontext(wire())), patch.object(
            bench.time, "perf_counter", side_effect=[12.0]
        ):
            release = []
            answer, returned_usage, first = bench.stream_answer({}, on_first=lambda: release.append(True))
        self.assertEqual(release, [True])
        self.assertEqual((answer.text, answer.finish, returned_usage, first), ("The requested code", "stop", usage, 12.0))
        self.assertTrue(answer.auxiliary)


if __name__ == "__main__":
    unittest.main()
