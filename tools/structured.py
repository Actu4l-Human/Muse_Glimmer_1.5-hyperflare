#!/usr/bin/env python3
"""Opt-in native JSON Schema with local structural and domain validation and at most one correction.

  python3 tools/structured.py --receipt FILE --build BUILD

Run on dedicated loopback 256K exact DFlash2, PDF=1, cache off. Only the final grade consults the reference.
The validator sees the parsed value, never server metadata. It returns None for success or a reason for rejection;
its text is never forwarded. Transport failures, incomplete generations and tool calls are not retried.
"""
import argparse
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import uuid

import client
import quality_cases as qc
from receipts import write_receipt

MODES = ('prompt', 'schema', 'schema-balanced', 'schema-retry')
KEYWORDS = {'integer': ('minimum', 'maximum'), 'number': ('minimum', 'maximum'),
            'string': ('minLength', 'maxLength'), 'array': ('minItems', 'maxItems', 'items'),
            'object': ('properties', 'required', 'additionalProperties'), 'boolean': (), 'null': ()}


class SchemaUnsupported(client.ApiError):
    """The local validator refuses unsupported grammar constraints before sending anything."""


class InvalidOutput(client.ApiError):
    def __init__(self, reason, calls, reply):
        super().__init__(f'invalid structured output ({reason}) after {calls} request(s)')
        self.reason, self.calls, self.reply = reason, calls, reply


def parse_json(text):
    """Use the grader's duplicate-key and constant checks, but keep decimal tokens exact for validation."""
    try:
        return json.loads(text, object_pairs_hook=qc._pairs, parse_constant=qc._constant, parse_float=Decimal)
    except (InvalidOperation, RecursionError):
        raise ValueError('invalid numeric literal or nesting depth') from None


def check_json(value):
    """Validate a schema or allowed evidence tree and return its encoded size."""
    try:
        return sum(map(len, client.json_chunks(value)))
    except (TypeError, ValueError, RecursionError):
        raise SchemaUnsupported('constraints must be finite JSON') from None


def _number(value):
    # Python callers may supply floats. Compare their JSON spelling, not the binary approximation.
    if type(value) is float and math.isfinite(value):
        return Decimal(str(value))
    if type(value) is int or type(value) is Decimal and value.is_finite():
        return value
    return None


def check_schema(schema, depth=0):
    if not depth and check_json(schema) > 65536:
        raise SchemaUnsupported('schema exceeds 64 KiB')
    kind = schema.get('type') if isinstance(schema, dict) else None
    if depth > 16 or not isinstance(kind, str) or kind not in KEYWORDS:
        raise SchemaUnsupported('need one explicit JSON type, at most 16 levels deep')
    if schema.keys() - {'type', 'title', 'description', 'enum', 'const', *KEYWORDS[kind]}:
        raise SchemaUnsupported('unsupported keyword for JSON type')
    if any(not isinstance(schema.get(k, ''), str) for k in ('title', 'description')):
        raise SchemaUnsupported('schema annotations must be strings')
    if kind == 'object':
        props, required = schema.get('properties'), schema.get('required', [])
        if (not isinstance(props, dict) or not all(isinstance(k, str) for k in props)
                or not isinstance(required, list) or not all(isinstance(k, str) and k in props for k in required)
                or len(set(required)) != len(required) or schema.get('additionalProperties') is not False):
            raise SchemaUnsupported('objects must list their properties and forbid additional properties')
        for item in props.values():
            check_schema(item, depth + 1)
    elif kind == 'array':
        check_schema(schema.get('items'), depth + 1)
    if kind in ('string', 'array', 'integer', 'number'):
        lower, upper = KEYWORDS[kind][:2]
        for key in (lower, upper):
            if key not in schema:
                continue
            value = schema[key]
            if _number(value) is None or (kind in ('string', 'array') and
                                          (type(value) is not int or not 0 <= value <= 65536)):
                raise SchemaUnsupported('invalid JSON bounds')
        if lower in schema and upper in schema and _number(schema[lower]) > _number(schema[upper]):
            raise SchemaUnsupported('inverted JSON bounds')
    if 'const' in schema or 'enum' in schema:
        choices = schema.get('enum', [schema.get('const')])
        plain = {k: v for k, v in schema.items() if k not in ('enum', 'const')}
        if ('enum' in schema and 'const' in schema or not isinstance(choices, list) or not 1 <= len(choices) <= 256
                or any(fits(item, plain) for item in choices)):
            raise SchemaUnsupported('invalid enum or constant for the declared type')


def equal_value(value, expected, *, typed=False):
    """Exact JSON equality, not the benchmark tolerance. Evidence can also require integer syntax."""
    if type(expected) in (int, float, Decimal):
        if typed and type(expected) is int:
            return type(value) is int and value == expected
        number = _number(expected)
        return number is not None and _number(value) == number
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(equal_value(a, b, typed=typed) for a, b in zip(value, expected))
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            equal_value(value[k], v, typed=typed) for k, v in expected.items())
    return value == expected


def fits(value, schema):
    kind = schema['type']
    if kind == 'number':
        if _number(value) is None:
            return 'wrong-type'
    elif type(value) is not {'string': str, 'array': list, 'object': dict, 'integer': int,
                              'boolean': bool, 'null': type(None)}[kind]:
        return 'wrong-type'
    if 'enum' in schema and not any(equal_value(value, v) for v in schema['enum']):
        return 'not-in-enum'
    if 'const' in schema and not equal_value(value, schema['const']):
        return 'wrong-constant'
    if kind == 'object':
        props = schema['properties']
        if value.keys() - props.keys() or set(schema.get('required', ())) - value.keys():
            return 'wrong-keys'
        for k, v in value.items():
            if reason := fits(v, props[k]):
                return reason
    elif kind in ('string', 'array', 'integer', 'number'):
        lo, hi = KEYWORDS[kind][:2]
        x = len(value) if kind in ('string', 'array') else _number(value)
        if not _number(schema.get(lo, x)) <= x <= _number(schema.get(hi, x)):
            return 'out-of-range'
        if kind == 'array':
            for item in value:
                if reason := fits(item, schema['items']):
                    return reason
    return None


def judge(reply, schema, validate=None):
    if reply.tool_calls or reply.finish_reason == 'tool_calls':
        return 'tool-call'
    if reply.finish_reason != 'stop':
        return 'truncated' if reply.finish_reason == 'length' else 'incomplete'
    if len(reply.content) > 1 << 20:
        return 'oversized'
    try:
        value = parse_json(reply.content)
    except ValueError:
        return 'bad-json'
    if reason := fits(value, schema):
        return reason
    if validate is not None and validate(value) is not None:
        return 'invalid-value'
    return None


def generate(ask, messages, schema, *, max_tokens, validate=None, retry=False):
    check_schema(schema)
    fmt = {'type': 'json_schema', 'json_schema': {'name': 'reply', 'strict': True, 'schema': schema}}
    history = messages
    for attempt in (1, 2):
        reply = ask(history, max_tokens=max_tokens, response_format=fmt)
        reason = judge(reply, schema, validate)
        if not reason:
            return reply
        if not retry or attempt == 2 or reason in ('tool-call', 'truncated', 'incomplete', 'oversized'):
            raise InvalidOutput(reason, attempt, reply)
        history = [*messages, {'role': 'assistant', 'content': reply.content}, {'role': 'user', 'content':
                   f'The result failed validation ({reason}). Recheck the source and every value. Return corrected JSON only.'}]


def record(**props):
    return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}


def tasks():
    """Native shapes use fields requested in the input, never answer fields taken from the reference."""
    import applied_cases
    text, num = {'type': 'string'}, {'type': 'integer'}
    for case in applied_cases.cases():
        if case.id.startswith('ruler-keys-'):
            source = case.messages[0]['content']
            names = re.search(r'codes of the vaults ([A-Z, ]+)\.', source)[1].split(', ')
            facts = dict(re.findall(r'access code of vault ([A-Z]+) is (\d+)\.', source))
            schema = record(**dict.fromkeys(names, num))
            def check(obj, facts=facts):
                if any(facts.get(k) != str(v) for k, v in obj.items()):
                    return 'source'
        elif case.id.startswith('ruler-rain-'):
            source = case.messages[0]['content']
            reports = re.findall(r'Station ([A-Z]+) logged (\d+) millimetres of rain\.', source)
            schema = record(top=text, top_total=num, entries=num, total=num)
            def check(obj, reports=reports):
                # Verify the accounting identities, not the reference's winning station.
                values = [int(v) for station, v in reports if station == obj['top']]
                if (not values or obj['entries'] != len(values) or obj['top_total'] != sum(values)
                        or obj['total'] != sum(int(v) for _, v in reports)):
                    return 'accounting'
        elif case.id == 'ocr-lines':
            schema = {'type': 'array', 'items': text, 'minItems': 3, 'maxItems': 3}
            def check(lines):
                if not all(re.fullmatch(r'[A-Z]+ [0-9]+-[A-Z][0-9]', line) for line in lines):
                    return 'format'
        elif case.id == 'chart-bars':
            schema = record(tallest=text, shortest=text, sum_over_40=num)
            def check(obj):
                if obj['tallest'] == obj['shortest'] or obj['sum_over_40'] < 0:
                    return 'labels'
        elif case.id == 'diagram-route':
            schema = record(end=text, isolated=text, steps=num)
            def check(obj):
                if obj['end'] == obj['isolated'] or not 1 <= obj['steps'] <= 5:
                    return 'route'
        elif case.id == 'pdf-regions':
            schema = record(top=text, total=num)
            def check(obj):
                if not obj['top'].strip() or obj['total'] <= 0:
                    return 'region'
        else:
            continue
        yield case, schema, check


def main(argv=None):
    import prefill_quality as pq
    import quality_lab as lab
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--build', required=True)
    a = p.parse_args(argv)
    if not re.fullmatch('[0-9a-f]{12}', a.build) or urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        p.error('need a 12-hex build ID and a dedicated loopback server')
    doc = {'schema': 'structured-v1', 'trial_id': uuid.uuid4().hex, **pq.preflight(), 'build': a.build, 'results': []}
    for index, (case, schema, check) in enumerate(tasks()):
        for mode in MODES[index % 4:] + MODES[:index % 4]:
            trial = lab.Trial('instant' if mode in ('prompt', 'schema') else 'balanced', None)
            start = time.monotonic()
            reply, reason = None, None
            try:
                if mode == 'prompt':
                    reply = trial.ask(case.messages, max_tokens=case.max_tokens)
                else:
                    reply = generate(trial.ask, case.messages, schema, max_tokens=case.max_tokens,
                                     validate=check, retry=mode == 'schema-retry')
                reason = judge(reply, schema, check)
            except InvalidOutput as exc:
                reply, reason = exc.reply, exc.reason
            except lab.Truncated:
                reason = 'truncated'
            grade = case.grade(reply.content, reply.tool_calls) if reply else reason
            row = {'id': case.id, 'method': mode, 'seed': None, 'requests': trial.requests,
                   'valid_json': reply is not None and grade != 'bad-json', 'validated': reason is None,
                   'correct': not reason and not grade, 'reason': reason or grade, 'elapsed_s': time.monotonic() - start}
            doc['results'].append(row)
            print(case.id, mode, row['reason'] or 'correct', len(trial.requests), flush=True)
    doc['summary'] = lab.summarize(doc['results'])
    write_receipt(a.receipt, doc)
    print(json.dumps(doc['summary']))
    return client.PASS


if __name__ == '__main__':
    client.run(main)
