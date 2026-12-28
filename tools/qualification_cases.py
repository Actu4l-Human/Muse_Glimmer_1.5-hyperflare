"""Qualification 2026-12: held out from the client policy and isolated from feedback checks.

The IDs and checkers below were fixed before policy tuning. Only use them to grade a finished run.
The previous skills/heldout cases remain development sets. Never execute code from a downloaded file.
"""
from dataclasses import dataclass
import base64
import json
from pathlib import Path
import re

import academic_cases as academic_data
import client
import code_cases
import heldout_cases
import heldout_code
import quality_cases as qc
import visioncheck

VERSION = 'qualification-2026-12-v1'
GSM = (811, 837, 922, 1013, 1259, 1300)
MATH = ('intermediate_algebra/279', 'intermediate_algebra/1849', 'algebra/892', 'counting_and_probability/159',
        'intermediate_algebra/966', 'precalculus/986')
INSTRUCTIONS = {3619: '<entry>[name] [price] [date]</entry>', 3709: '"Rhapsody: a sparkling citrus bouquet."',
                3710: '<<Dreams>>\n*Quiet* nights and *peaceful* rest.\nP.P.S Rest.',
                3748: 'The dog had a busy day.\n******\nA dog dreams all day.'}
FORM = 'f1040--2024.pdf'
FORM_SOURCE = academic_data.Source('https://www.irs.gov/pub/irs-prior/' + FORM,
                                  '0a7a54354283044cb41373c6faabfa50955d44bdf91b4b76fa1ca2bf13f6d718', 163287)


def academic(directory):
    data = academic_data.verified_rows(directory)
    earlier = {c.id for c in academic_data.build(data)} | {c.id for c in heldout_cases._academic(data)}
    out = []
    for number in GSM:
        row = data['gsm8k'][number]
        out.append(academic_data._math_case(f'gsm8k-{number}', 'gsm8k', row['question'],
                  int(row['answer'].rpartition('####')[2].strip().replace(',', '')), 1024))
    problems = {r['unique_id']: r for r in data['math-500']}
    for key in MATH:
        uid = 'test/' + key + '.json'
        row = problems[uid]
        name = 'math500-' + re.sub('[^a-z0-9]+', '-', uid.lower()).strip('-')
        out.append(academic_data._math_case(name, 'math-500', row['problem'], int(row['answer']), 3072))
    prompts = {r['key']: r for r in data['ifeval']}
    for key, answer in INSTRUCTIONS.items():
        row = prompts[key]
        if any(x.startswith(f'ifeval-{key}-') for x in earlier):
            raise client.ApiError('overlap in qualification instructions')
        out.append(qc.Case(f'ifeval-{key}-multi', 'ifeval', [{'role': 'user', 'content': row['prompt']}], 1024, None,
                 heldout_cases.instructions_grader(row['instruction_id_list'], row['kwargs']), (answer, [])))
    if any(x.id in earlier for x in out):
        raise client.ApiError('a qualification task duplicates earlier public data')
    for name, prompt, answer in (
        ('ru-bins', 'На складе 8 ящиков по 36 деталей. Из них 18 деталей бракованные. Половину годных деталей уже '
         'отправили. Сколько полных наборов по 9 штук можно собрать из оставшихся годных деталей?', 15),
        ('ru-residues', 'Сколько целых чисел от 1 до 720 включительно делятся на 8 или на 12, но не на оба числа сразу?', 90)):
        out.append(academic_data._math_case(name, 'reasoning-ru', prompt, answer, 1024))
    return out


def is_multiply_prime(a):
    if a < 2:
        return False
    count, divisor = 0, 2
    while a > 1:
        if a % divisor == 0:
            count += 1
            a //= divisor
        else:
            divisor += 1
    return count == 3


def sum_squares(lst):
    return sum(n ** (2 if i % 3 == 0 else 3 if i % 4 == 0 else 1) for i, n in enumerate(lst))


def cycpattern_check(a, b):
    return not b or any(b[i:] + b[:i] in a for i in range(len(b)))


def is_Monotonic(arr):
    return arr == sorted(arr) or arr == sorted(arr, reverse=True)


def reverse_vowels(text):
    vowels = 'aeiouAEIOU'
    backward = iter([c for c in reversed(text) if c in vowels])
    return ''.join(next(backward) if c in vowels else c for c in text)


def find_even_pair(numbers):
    odd = sum(n % 2 for n in numbers)
    even = len(numbers) - odd
    return (odd * (odd - 1) + even * (even - 1)) // 2


@dataclass(frozen=True)
class Probe:
    """Public examples only. Never pass the release's hidden input list or grading closure to a solver."""
    name: str
    inputs: list
    expected: list


CODE = {
    'HumanEval/75': (is_multiply_prime, [[30], [12], [4]], None),
    'HumanEval/142': (sum_squares, [[[1, 2, 3]], [[]], [[-1, -5, 2, -1, -5]]], None),
    'HumanEval/154': (cycpattern_check, [['abcd', 'abd'], ['abab', 'baa'], ['hello', 'ell']],
                      'Проверьте, является ли второе слово b или любой его циклический сдвиг подстрокой первого слова a.'),
    'Mbpp/68': (is_Monotonic, [[[6, 5, 4, 4]], [[1, 2, 1]]], None),
    'Mbpp/131': (reverse_vowels, [['Python'], ['hello']], None),
    'Mbpp/166': (find_even_pair, [[[5, 4, 7, 2, 1]], [[2, 2, 4]]],
                 'Посчитайте количество пар индексов i < j, для которых побитовое исключающее ИЛИ элементов списка чётно.')}


def programs(directory, evaluate):
    previous = {t[1] for t in (*code_cases.TASKS, *heldout_code.TASKS)}
    if previous & CODE.keys():
        raise client.ApiError('coding selection overlaps a prior release task')
    rows = {}
    for filename, _, digest in code_cases.RELEASES:
        rows.update(code_cases._records(Path(directory) / filename, digest, CODE.keys()))
    out = []
    for key, (oracle, examples, ru) in CODE.items():
        row = rows.get(key)
        if not row or row['entry_point'] != oracle.__name__ or not row['plus_input']:
            raise client.ApiError('missing qualification program or unrecognized entry point')
        name = row['entry_point']
        probe = Probe(name, examples, [oracle(*a) for a in examples])
        public = json.dumps(list(zip(examples, probe.expected)), ensure_ascii=False)
        args = row['base_input'] + row['plus_input']
        for language in (['en', 'ru'] if ru else ['en']):
            if language == 'ru':
                prompt = ru + '\nПримеры [аргументы, результат]: ' + public + '\n' + code_cases.RULE_RU.format(name=name)
            else:
                prompt = row['prompt'].strip() + '\nExamples [arguments, result]: ' + public + '\n' + code_cases.RULE.format(name=name)
            case = code_cases._case(key.replace('/', '-').lower() + '-' + language, prompt, name, args, oracle, evaluate)
            out.append((case, probe))
    return out


def _record(name, category, content, expected):
    return qc.Case(name, category, [{'role': 'user', 'content': content}], 240, None, qc.json_grader(expected),
                   (json.dumps(expected, ensure_ascii=False), []))


def source_questions():
    """Expose input documents separately so full and retrieved arms share the same corpus and grader."""
    for index, (name, tokens, records, question, answer) in enumerate((
        ('shipping', 12000, ('Shipment LK-203: 140 pieces, preliminary estimate only.',
            'Depot ALPINE handles LK-203 in bay 19.', 'LK-203A: 91 pieces. Do not confuse with LK-203.',
            'Final count for shipment LK-203 supersedes preliminary: 87 pieces.'),
         'For LK-203 only, give its bay and final piece count as JSON with integer fields bay and pieces.',
         {'bay': 19, 'pieces': 87}),
        ('maintenance', 25000, ('Pump IX-49 is installed on board SABLE.', 'A cancelled memo for IX-49 says 15 hours.',
            'Final schedule: board SABLE runs for 54 hours.', 'IX-49 downtime was 7 hours of the scheduled period.'),
         'For pump IX-49, return JSON only with board (string) and productive hours (integer field hours). Ignore cancelled memos.',
         {'board': 'SABLE', 'hours': 47}),
        ('catalogue', 60000, ('Действующий заказ ЛТ-885 состоит из 13 ящиков.', 'ЛТ-885: старая цена 47 рублей отменена.',
            'Новое правило: за каждый ящик ЛТ-885 нужно заплатить 71 рубль.', 'Для ЛТ-885 действует разовая скидка 24 рубля на заказ.'),
         'Какова итоговая стоимость заказа ЛТ-885 после скидки? Ответьте только JSON с целыми полями count (ящики) и total (рубли).',
         {'count': 13, 'total': 899}),
        ('controls', 38000, ('Job TUNGSTEN-8 was moved to the east cluster.', 'TUNGSTEN-8 has 9 workers, each with 4 threads.',
            'The east cluster reserves 3 threads per job for coordination.', 'TUNGSTEN-80 has 81 threads, independent of the other jobs.'),
         'Return only JSON for TUNGSTEN-8: cluster (string) and usable threads after the cluster reservation (integer threads).',
         {'cluster': 'east', 'threads': 33}))):
        sources = {}
        for i, record in enumerate(records):
            filler = qc.hay(tokens // 4, 89001 + index * 10 + i, [])
            split = filler.find(' ', len(filler) // 2)
            sources[f'log-{i+1}.txt'] = filler[:split] + '\n' + record + '\n' + filler[split+1:]
        yield name, sources, question, answer


def sources():
    return [_record(name, 'long-context', '\n\n'.join(parts.values()) + '\n\n' + question, answer)
            for name, parts, question, answer in source_questions()]


def media(directory):
    directory = Path(directory)
    form = academic_data._pinned(directory / FORM, FORM_SOURCE)
    try:
        invoice, shot = [(directory / name).read_bytes() for name in ('invoice.pdf', 'queue.png')]
    except OSError:
        raise client.ApiError('prepare the invoice and offscreen GTK capture with qualification_media.py') from None
    if (not invoice.startswith(b'%PDF-') or not shot.startswith(b'\x89PNG\r\n\x1a\n')
            or max(len(invoice), len(shot)) > 4 << 20):
        raise client.ApiError('invalid qualification media')
    def attach(data):
        return {'type': 'file', 'file': {'filename': 'source.pdf', 'file_data':
                'data:application/pdf;base64,' + base64.b64encode(data).decode()}}
    def user(part, question):
        return [part, {'type': 'text', 'text': question}]
    return [
        _record('form', 'pdf', user(attach(form), 'Read the printed year on page 1 and the number of the line labelled '
                'Total payments on page 2. Return only JSON with integer fields year and line.'), {'year': 2024, 'line': 33}),
        _record('credits', 'pdf', user(attach(invoice), 'For item BD-17 only, combine every order and the adjustment. '
                'Return only JSON giving net units and net amount in USD as integers with keys units and amount.'),
                {'units': 11, 'amount': 352}),
        _record('queue', 'image', user(visioncheck.image_part(shot), 'По снимку экрана верните только JSON с полями '
                'build (код сборки, строка), errors (ошибки, целое) и retries (повторы, целое).'),
                {'build': 'RU-4827', 'errors': 3, 'retries': 12})]
