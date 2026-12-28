"""Opt-in correction and candidate selection. No grader, model answer key or private test enters a request."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
import re
import time

import client
import code_cases
import code_sandbox
import structured
from request_policy import PROFILES


@dataclass
class Selection:
    reply: client.Reply = field(repr=False)
    rounds: list


class Rejected(client.ApiError):
    def __init__(self, rounds):
        super().__init__('no verified answer after ' + str(sum(len(x['reasons']) for x in rounds)) + ' calls')
        self.rounds = rounds


def python_check(image, name, inputs, expected):
    """Only tests explicitly visible to a developer. Never supply hidden evaluation cases here."""
    if (not re.fullmatch(r'sha256:[a-f0-9]{64}', image or '') or not isinstance(name, str) or not name.isidentifier()
            or not isinstance(inputs, list) or not 0 < len(inputs) <= 128 or not all(isinstance(a, list) for a in inputs)
            or not isinstance(expected, list) or len(expected) != len(inputs)
            or not code_cases._json_exact(inputs) or not code_cases._json_exact(expected)):
        raise client.ApiError('supply a trusted immutable sandbox image and 1–128 public test cases')

    def check(reply):
        blocks = code_cases.FENCE.findall(reply.content)
        if len(blocks) > 1 or blocks and code_cases.DEFINITION.search(code_cases.FENCE.sub('', reply.content)):
            return 'bad-source'
        source = blocks[0] if blocks else reply.content
        return code_sandbox.diagnostic(image, source, name, inputs, expected)
    return check


def integer_vote(reply):
    """Agreement on an integer answer, not on intermediate reasoning. Agreement alone is not proof."""
    last = reply.content.strip().splitlines()
    match = last and re.fullmatch(r'ANSWER:\s*(-?[0-9]{1,100})', last[-1].strip())
    return int(match[1]) if match else None


def record_check(allowed, totals):
    """Check evidence supplied by a caller: type-sensitive membership and exact integer sums, with no tolerance."""
    if (not isinstance(allowed, dict) or not isinstance(totals, dict) or not (totals or allowed)
            or not all(isinstance(k, str) for k in totals)
            or not all(isinstance(v, list) and v for v in allowed.values())
            or not all(isinstance(v, list) and v and all(type(n) is int for n in v) for v in totals.values())):
        raise client.ApiError('provide evidence as nonempty lists of allowed JSON values or integer summands by field')
    structured.check_json(allowed)
    sums = {key: sum(values) for key, values in totals.items()}

    def check(obj):
        if not isinstance(obj, dict):
            return 'wrong-type'
        if any(k not in obj or not any(structured.equal_value(obj[k], v, typed=True) for v in values)
               for k, values in allowed.items()):
            return 'source-mismatch'
        if any(type(obj.get(k)) is not int or obj[k] != value for k, value in sums.items()):
            return 'sum-mismatch'
        return None
    return check


def tool_check(tools):
    """A proposal only. Verify all arguments against the offered closed schemas before returning a call."""
    try:
        schemas = {t['function']['name']: t['function']['parameters'] for t in tools}
    except (TypeError, KeyError):
        raise client.ApiError('provide named functions with argument schemas') from None
    if not schemas or len(schemas) != len(tools) or any(not isinstance(k, str) or not k for k in schemas):
        raise client.ApiError('require distinct function names')
    for schema in schemas.values():
        structured.check_schema(schema)

    def check(reply):
        if reply.finish_reason != 'tool_calls' or not reply.tool_calls:
            return 'invalid-tool'
        ids = set()
        for call in reply.tool_calls:
            name, ident = call.get('name'), call.get('id')
            if (not isinstance(name, str) or name not in schemas or not isinstance(ident, str)
                    or not ident.strip() or ident in ids):
                return 'invalid-tool'
            ids.add(ident)
            try:
                args = structured.parse_json(call['arguments'])
            except (KeyError, ValueError, TypeError):
                return 'invalid-arguments'
            if structured.fits(args, schemas[name]):
                return 'invalid-arguments'
        return None
    return check


REASONS = code_sandbox.ERRORS | {'bad-source', 'bad-result', 'no-result', 'bad-json', 'invalid-value',
              'invalid-tool', 'invalid-arguments', 'source-mismatch', 'sum-mismatch', 'wrong-keys', 'wrong-type',
              'not-in-enum', 'out-of-range', 'wrong-constant', 'empty', 'truncated', 'incomplete', 'oversized'}


def _reason(value):
    if value is None:
        return None
    if isinstance(value, str) and (value in REASONS or re.fullmatch('assertion-[1-9][0-9]{0,2}', value)):
        return value
    return 'invalid-value'


def escalation(profile):
    return {'instant': 'balanced', 'light': 'balanced', 'standard': 'balanced',
            'balanced': 'extended', 'extended': 'reasoning'}.get(profile, profile)


def solve(send, messages, *, profile, verify=None, vote=None, corrections=0, candidates=1, seed=None,
          allow_tools=False, observe=None):
    """Call send(history, resolved_profile, seed) per proposal. Never repeat side effects or transport errors.

    A single objective check selects the first verified proposal in seed order; a vote needs an absolute
    majority. A correction is one additional call, not a second fanout. All calls and grading are charged.

    A round records every proposal by ordinal with the seed and mode it used, and names the strategy from those
    modes: a greedy first proposal with sampled followers is 'mixed', whatever seed the caller started from.
    """
    if (type(candidates) is not int or candidates not in (1, 2, 4)
            or type(corrections) is not int or corrections not in (0, 1, 2) or profile not in PROFILES
            or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**31))
            or not (verify or vote) or allow_tools and verify is None):
        raise client.ApiError('need a supported width, effort, seed, retry limit and objective checker or vote')
    rounds = []
    history = messages
    for attempt in range(corrections + 1):
        start = time.monotonic()
        seeds = [seed] if attempt or candidates == 1 else [seed] + [((seed or 0) + i) % 2**31 for i in range(1, candidates)]
        modes = ['greedy' if s is None else 'sampled' for s in seeds]
        if len(seeds) == 1:
            replies = [send(history, profile, seeds[0])]
        else:
            with ThreadPoolExecutor(max_workers=candidates) as pool:
                futures = [pool.submit(copy_context().run, send, history, profile, s) for s in seeds]
                replies = [f.result() for f in futures]
        valid, reasons = [], []
        for index, reply in enumerate(replies):
            if reply.finish_reason == 'length':
                why = 'truncated'
            elif (reply.tool_calls or reply.finish_reason == 'tool_calls') and not allow_tools:
                why = 'invalid-tool'
            elif reply.finish_reason not in ('tool_calls', 'stop'):
                why = 'incomplete'
            elif not reply.tool_calls and not reply.content.strip():
                why = 'empty'
            else:
                why = _reason(verify(reply)) if verify else None
            value = vote(reply) if vote and not why else None
            if not why and vote and value is None:
                why = 'invalid-value'
            if not why:
                valid.append((index, value))
            reasons.append(why)
        agreement = 0
        chosen = None
        if valid:
            if vote:
                value, agreement = Counter(x for _, x in valid).most_common(1)[0]
                if agreement * 2 > len(replies):
                    chosen = next(i for i, x in valid if x == value)
            else:
                chosen = valid[0][0]
        row = {'profile': profile, 'strategy': 'mixed' if len(set(modes)) > 1 else modes[0],
               'reasons': reasons, 'agreement': agreement, 'selected': chosen, 'elapsed_s': round(time.monotonic() - start, 6),
               'proposals': [{'attempt': attempt, 'ordinal': i, 'seed': s, 'mode': modes[i], 'reason': reasons[i]}
                             for i, s in enumerate(seeds)]}
        rounds.append(row)
        if observe:
            observe(row)
        if chosen is not None:
            return Selection(replies[chosen], rounds)
        # Disagreement alone cannot be resolved by accepting a lone, unverified tie-breaker.
        if attempt == corrections or vote or any(why in ('incomplete', 'truncated', 'oversized') for why in reasons):
            break
        previous = replies[0]
        prefix = [] if previous.tool_calls else [{'role': 'assistant', 'content': previous.content}]
        history = [*messages, *prefix, {'role': 'user', 'content':
                   f'Public validation failed: {reasons[0]}. Correct the result using the original instructions. '
                   'Return the complete corrected answer, without commentary.'}]
        profile = escalation(profile)
    raise Rejected(rounds)
