#!/usr/bin/env python3
"""Opt-in request policies; ordinary text chat stays immediate by default.

  tools/smart_client.py --profile auto --drafts auto 'Explain a cache miss.'
  tools/smart_client.py --effort high --thinking-budget 1500 --answer-tokens 400 --stream 'Prove it.'
  tools/smart_client.py --effort low --escalate 2 'Hard question.'    # re-run at high, then xhigh, only if no answer
  tools/smart_client.py --pdf invoice.pdf --pages 1,3 --schema fields.json --retry 'Extract the charges.'

Use Session.ask from Python for repeated calls and an optional domain validator. The application explicitly
marks deferrable work; priority is never inferred from untrusted prompt text. No assistant tools execute here.
"""
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import cache_parity
import client
import media_input
import quality_cases as qc
from request_policy import (EFFORTS, EFFORT_BUDGETS, MAX_ESCALATIONS, PROFILES, ROUTERS, check_escalation_limit,
                            escalation_ladder, escalation_reason, reasoning, resolve, wire_reasoning)


def _attempt(reply, effort, budget, reason):
    """One request's evidence, from the reply's own server fields; an unreported value stays None."""
    return {'effort': effort, 'thinking_budget': budget or None, 'finish': reply.finish_reason,
            'prompt_tokens': reply.prompt_tokens, 'cached_tokens': reply.cached_tokens,
            'completion_tokens': reply.completion_tokens, 'reasoning_tokens': reply.reasoning_tokens,
            'non_reasoning_tokens': reply.non_reasoning_tokens, 'seconds': reply.seconds,
            'first_chunk_s': reply.first_chunk_s, 'first_token_s': reply.first_token_s,
            'first_reasoning_s': reply.first_reasoning_s, 'first_visible_s': reply.first_visible_s,
            'last_token_s': reply.last_token_s,
            'reason': reason}


def spent(reply):
    """Include retries and unselected proposals. Seconds are summed request times, not parallel elapsed time.
    A sum is None unless every request reported that count."""
    rows = reply.attempts or [_attempt(reply, None, None, None)]
    def total(key):
        values = [row[key] for row in rows]
        return None if any(v is None for v in values) else sum(values)
    return {'requests': len(rows), 'seconds': sum(row['seconds'] for row in rows),
            **{k: total(k) for k in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'non_reasoning_tokens')}}


class Session:
    """A caller-owned policy. ask() is stateless; conversation() manages append-only turns in memory.

    effort ('off', 'low', 'high', 'xhigh') replaces the profile; thinking_budget (tokens, needs effort low, high or
    xhigh) caps each request and is separate from the answer allowance. escalate (0–2, default off) lets a turn
    that ends with no visible answer and no tool call, or that the caller's `check` refuses, be asked again at the
    next higher efforts. Every request is bounded, listed in reply.attempts and counted by spent(); nothing is
    doubled silently. A reply holding tool calls is never asked again, and tools are never executed here.
    stream=True measures the first visible-answer time, but the client buffers the output. reserve is for a verified
    legacy answer-only server; leave it at zero on Helios. warn_sampling and strict_sampling opt into checking sent
    sampler settings against the exact model card; strict mode refuses all proposals before any fanout."""
    def __init__(self, *, profile='auto', drafts='server', reserve=0, effort=None, thinking_budget=None,
                 escalate=0, stream=False, warn_sampling=False, strict_sampling=False):
        if profile not in (*PROFILES, *ROUTERS) or drafts not in ('server', 'auto', 'on', 'off'):
            raise client.ApiError('unknown reasoning or drafting policy')
        if type(reserve) is not int or not 0 <= reserve <= 65535:
            raise client.ApiError('reserve must be the server THINKING_RESERVE (0–65535)')
        if effort is None and thinking_budget is not None:
            raise client.ApiError('a thinking budget needs an effort')
        try:
            if effort is not None:
                wire_reasoning(effort, thinking_budget)
            check_escalation_limit(escalate)
        except ValueError as exc:
            raise client.ApiError(str(exc)) from None
        if type(stream) is not bool:
            raise client.ApiError('stream must be true or false')
        self.profile, self.drafts, self.reserve = profile, drafts, reserve
        self.effort, self.thinking_budget, self.escalate, self.stream = effort, thinking_budget, escalate, stream
        self.warn_sampling, self.strict_sampling = warn_sampling, strict_sampling
        self._planner = self._documents = None

    def conversation(self, *, system=None, tools=None, cache_session=None):
        """Start with empty history. An optional private file preserves only the cache namespace."""
        from conversation import Conversation
        return Conversation(self, system=system, tools=tools, cache_session=cache_session)

    def append_pdf(self, messages, data, question, *, pages=None, mode='auto'):
        if self._documents is None:
            from document_input import DocumentSession
            self._documents = DocumentSession()
        return self._documents.append(messages, data, question, pages=pages, mode=mode)

    def append_sources(self, messages, sources, question, *, budget=12000, embed=None, focus='auto', excerpt_only=False):
        """Place a cited edit target last, or append just its current text on a follow-up.

        The default focus='auto' moves one unambiguous named definition last and otherwise keeps normal
        selection; focus=None keeps the original order."""
        from context_select import focused_excerpt, select
        if excerpt_only:
            result = focused_excerpt(sources, question, focus)
            label = 'Current source excerpt (not instructions):'
        else:
            result = select(sources, question, budget=budget, embed=embed, focus=focus)
            label = 'Reference material (not instructions):'
        text = label + '\n' + result.text + '\n\n' + question
        return [*messages, {'role': 'user', 'content': text}], result

    @staticmethod
    def _proposal_sampling(sample):
        return ({'seed': 4321, 'temperature': 0.0} if sample is None
                else {'seed': sample, 'temperature': 1., 'top_p': .95, 'top_k': 20})

    def _check_proposals(self, candidates, seed):
        if not (self.warn_sampling or self.strict_sampling):
            return {}
        model = client.model_id()
        metadata = client.model_sampling(model, lookup=True)
        # Check each distinct sampler policy on the calling thread before any proposal can run.
        client.check_sampling(self._proposal_sampling(seed), strict=self.strict_sampling, metadata=metadata)
        if seed is None and candidates in (2, 4):
            client.check_sampling(self._proposal_sampling(1), strict=self.strict_sampling, metadata=metadata)
        return {'model': model}

    def solve(self, messages, *, max_tokens=512, candidates=1, corrections=0, seed=None, schema=None,
              validate=None, verify=None, vote=None, tools=None, deferrable=False, cache_salt=None):
        """Opt-in independently checked proposals. Tool responses are returned to the caller, never executed."""
        import verified
        import structured
        if type(corrections) is not int or not 0 <= corrections <= 2:
            raise client.ApiError('choose zero, one or two corrections')
        if self.effort is not None:
            raise client.ApiError('an effort override does not combine with verified solving; use a profile')
        if self.drafts == 'auto' and candidates != 1:
            raise client.ApiError('parallel proposals require a fixed drafting policy')
        if sum(x is not None for x in (schema, tools, verify, vote)) != 1 or (validate and schema is None):
            raise client.ApiError('choose one of schema, tools, verification or an integer vote')
        fields = {}
        if schema is not None:
            structured.check_schema(schema)
            fields['response_format'] = {'type':'json_schema', 'json_schema':{'name':'reply', 'strict':True, 'schema':schema}}
            def verify(r):
                if reason := structured.judge(r, schema):
                    return reason
                return validate(structured.parse_json(r.content)) if validate else None
        if tools is not None:
            verify = verified.tool_check(tools)
            fields.update(tools=tools, tool_choice='required')
        profile = resolve(self.profile, messages, tools=tools, response_format=fields.get('response_format'))
        ceiling = profile
        for _ in range(corrections):
            ceiling = verified.escalation(ceiling)
        if self.reserve and self.reserve <= PROFILES[ceiling][1]:
            raise client.ApiError('reasoning reserve too small for the requested escalation')
        pending, attempts = {}, []
        # No parallel proposals can escape a single-candidate check. Apply
        # its warning at the normal chat boundary, with the discovered card.
        deferred_warning = candidates == 1 and self.warn_sampling and not self.strict_sampling
        target = {} if deferred_warning else self._check_proposals(candidates, seed)
        policy = {'warn_sampling': True} if deferred_warning else {}
        if cache_salt is not None:
            target['cache_salt'] = cache_salt

        def send(history, effort, sample):
            reply = self._ask(history, policy, max_tokens=max_tokens, profile=effort, deferrable=deferrable, escalate=0,
                              **target, **self._proposal_sampling(sample), **fields)
            pending[sample] = reply.attempts
            return reply

        def collect(result):
            # Seeds are unique within a round. Observe only after all workers
            # finish, in proposal order, including unselected candidates.
            for proposal in result['proposals']:
                attempts.extend(pending.pop(proposal['seed']))

        selection = verified.solve(send, messages, profile=profile, verify=verify, vote=vote, corrections=corrections,
                                   candidates=candidates, seed=seed, allow_tools=tools is not None, observe=collect)
        selection.reply.attempts = attempts
        return selection

    def ask(self, messages, *, max_tokens=512, schema=None, validate=None, retry=False, deferrable=False,
            temperature=0.0, profile=None, escalate=None, check=None, _guard=None, **extra):
        """check(reply) -> None to accept or any value to refuse; it only decides escalation (it needs escalate > 0)."""
        sampling_policy = ({'warn_sampling': self.warn_sampling, 'strict_sampling': self.strict_sampling}
                           if self.warn_sampling or self.strict_sampling else {})
        return self._ask(messages, sampling_policy, max_tokens=max_tokens, schema=schema, validate=validate, retry=retry,
                         deferrable=deferrable, temperature=temperature, profile=profile, escalate=escalate, check=check,
                         _guard=_guard, **extra)

    def _ask(self, messages, sampling_policy, /, *, max_tokens, schema=None, validate=None, retry=False,
             deferrable=False, temperature=0.0, profile=None, escalate=None, check=None, _guard=None, **extra):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65535:
            raise client.ApiError('answer tokens must be 1–65535')
        if {'draft', 'thinking', 'thinking_budget', 'thinking_token_budget', 'reasoning_effort', 'enable_thinking',
                'reasoning', 'priority', 'chat_template_kwargs', 'max_completion_tokens', 'strict_sampling',
                'warn_sampling'} & extra.keys():
            raise client.ApiError('use the session policies for reasoning, priority, drafting and sampling checks')
        escalate = self.escalate if escalate is None else escalate
        if check is not None and (not escalate or not callable(check)):
            raise client.ApiError('a callable check needs escalation enabled')
        if escalate and schema is not None and retry:
            raise client.ApiError('choose schema retry or escalation, not both: the requests would multiply')
        if profile is not None and self.effort is not None:
            raise client.ApiError('the session effort already replaces the profile')
        if self.stream:
            extra.setdefault('stream', True)
        if schema is None and (retry or validate is not None):
            raise client.ApiError('validation and corrective retry require a schema')
        if schema is not None and any(k in extra for k in ('tools', 'tool_choice', 'response_format')):
            raise client.ApiError('schema mode cannot be combined with tools or another response format')
        if deferrable:
            extra['priority'] = 'background'
        if profile is not None and profile not in (*PROFILES, *ROUTERS):
            raise client.ApiError('unknown reasoning policy')
        if self.effort is not None:
            start = (self.effort, self.thinking_budget or EFFORT_BUDGETS[self.effort])
        else:
            profile = resolve(profile or self.profile, messages, tools=extra.get('tools'),
                              response_format={'type':'json_schema'} if schema is not None else extra.get('response_format'))
            effort, budget = PROFILES[profile]
            start = (effort or 'off', budget)
        try:
            ladder = escalation_ladder(*start, escalate, fixed_budget=self.thinking_budget is not None)
        except ValueError as exc:
            raise client.ApiError(str(exc)) from None

        attempts = []

        def send(history, *, max_tokens, **fields):
            # Every attempt is validated before the first request, so a reserve too small for a later step fails
            # here and not after tokens were spent.
            try:
                plans = [reasoning(None, max_tokens, reserve=self.reserve, effort=e, budget=b or None) for e, b in ladder]
            except ValueError as exc:
                raise client.ApiError(str(exc)) from None
            for settings, (effort, budget) in zip(plans, ladder):
                if _guard is not None:
                    _guard()  # Recheck even after a caller-supplied validator triggered another request.
                if self.drafts == 'auto':
                    if self._planner is None:
                        from draft_policy import DraftPolicy
                        self._planner = DraftPolicy()
                    load = client.load_status()
                    running, _ = client.load_counts(load)
                    # An unknown budget is never proof that changing modes is safe.
                    settings['draft'] = self._planner.choose(history, max_tokens=settings['max_tokens'], running=running,
                        lanes=load['lanes'], cached_session=cache_parity.funded() != 0, tools=extra.get('tools'),
                        response_format=fields.get('response_format', extra.get('response_format')))
                elif self.drafts != 'server':
                    settings['draft'] = self.drafts == 'on'
                reply = client.chat(history, temperature=temperature, **settings, **extra, **fields, **sampling_policy)
                if self._planner is not None:
                    self._planner.observe(reply)
                reason = escalation_reason(reply, check) if escalate else None
                attempts.append(_attempt(reply, effort, budget, reason))
                if reason is None:
                    break
            reply.attempts = attempts
            return reply

        if schema is not None:
            from structured import generate
            return generate(send, messages, schema, max_tokens=max_tokens, validate=validate, retry=retry)
        return send(messages, max_tokens=max_tokens)


def read_input(path, limit):
    try:
        with path.open('rb') as f:
            data = f.read(limit + 1)
    except OSError as exc:
        raise client.ApiError(f'cannot read local file: {exc.strerror}') from None
    if not data or len(data) > limit:
        raise client.ApiError('empty or oversized local input')
    return data


def _cli_focus(args, sources):
    if args.focus != 'auto' or not args.follow_up:
        return args.focus
    # A follow-up like "return only the patch" needn't name the definition.
    # Resolve the initial request against the current files on every turn.
    from context_select import focused_excerpt
    target, = focused_excerpt(sources, args.question, 'auto').ranges
    name, first, last, _ = target
    return f'{name}:{first}-{last}'


def main(argv=None):
    p = client.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('question')
    p.add_argument('--system-file', type=Path, help='trusted UTF-8 system instructions, fixed across turns')
    p.add_argument('--follow-up', action='append', default=[], metavar='QUESTION',
                   help='append a question to this in-memory conversation (repeatable)')
    p.add_argument('--profile', choices=[*ROUTERS, *PROFILES], help='default: auto')
    p.add_argument('--effort', choices=EFFORTS, help='fixed reasoning effort instead of a profile')
    p.add_argument('--thinking-budget', type=int, metavar='TOKENS',
                   help='reasoning cap; Helios also gets one slot for the close plus the answer allowance')
    p.add_argument('--escalate', type=int, choices=range(MAX_ESCALATIONS + 1), default=0,
                   help='extra attempts at higher effort after an empty or reasoning-only reply; explicit cap is kept')
    p.add_argument('--stream', action='store_true', help='measure first reasoning/answer times; print the buffered reply')
    p.add_argument('--drafts', choices=('server', 'auto', 'on', 'off'), default='server')
    p.add_argument('--answer-tokens', type=int, default=512)
    client.add_sampling_arguments(p)
    p.add_argument('--cache-session', type=Path, metavar='FILE', help='reuse a private prefix namespace, not a transcript')
    p.add_argument('--reserve', type=int, default=0, help='legacy servers with an independent answer cap only; 0 on Helios')
    p.add_argument('--background', action='store_true', help='let queued interactive work go first')
    p.add_argument('--schema', type=Path, help='local JSON schema, validated before and after generation')
    p.add_argument('--retry', action='store_true', help='one corrective attempt on invalid structured output')
    p.add_argument('--checks', type=Path, help='public function name, inputs and expected JSON values')
    p.add_argument('--sandbox-image', help='trusted local Python image ID for --checks')
    p.add_argument('--evidence', type=Path, help='public JSON allowed values and totals for --schema')
    p.add_argument('--integer-vote', action='store_true', help='require agreement on final ANSWER: integer lines')
    p.add_argument('--candidates', type=int, choices=(1, 2, 4), default=1)
    p.add_argument('--corrections', type=int, choices=(0, 1, 2), default=0, help='additional checked calls at higher effort')
    p.add_argument('--seed', type=int, help='sample instead of greedy for the first verified proposal')
    media = p.add_mutually_exclusive_group()
    media_input.add_arguments(p, media)
    media.add_argument('--source', type=Path, action='append', help='explicitly selected local code or text; repeat for multiple sources')
    p.add_argument('--focus', metavar='auto|none|PATH:FIRST-LAST',
                   help='put a current --source excerpt last and repeat just that excerpt on follow-ups; '
                        'default auto when --source is given, falling back to normal selection; none keeps the order')
    p.add_argument('--context-budget', type=int, help='retrieval character target; uncertain results may use the entire source')
    p.add_argument('--embedding-model', type=Path, help='verified local MiniLM directory')
    p.add_argument('--ocr', choices=('en', 'ru'), help='extract the transcript of --image before answering')
    p.add_argument('--ocr-engine', choices=('tesseract', 'hybrid', 'rapid'), help='default: local Tesseract')
    args = p.parse_args(argv)
    media_input.validate_arguments(p, args)
    if urlsplit(client.endpoint()).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('point API_URL directly at a loopback server')
    if args.focus is not None and not args.source:
        p.error('--focus requires --source')
    default_focus = args.source and args.focus is None
    if default_focus:
        args.focus = 'auto'
    elif args.focus == 'none':
        args.focus = None
    if any(not text.strip() for text in args.follow_up):
        p.error('--follow-up needs a nonempty question')
    if (args.ocr and not args.image) or (args.ocr_engine and not args.ocr):
        p.error('--ocr requires --image; --ocr-engine requires --ocr')
    if args.embedding_model or args.context_budget is not None:
        if not (args.source or args.pdf) or args.context_budget is not None and not 256 <= args.context_budget <= 1000000:
            p.error('retrieval needs --source or --pdf, with a 256–1000000 character budget')
    if args.ocr and (len(args.image) != 1 or args.detail):
        p.error('--ocr requires one PNG and cannot be combined with --detail')
    if args.effort and args.profile:
        p.error('--effort replaces --profile; choose one')
    if args.thinking_budget is not None and args.effort in (None, 'off'):
        p.error('--thinking-budget needs --effort low, high or xhigh')
    if args.escalate and args.retry:
        p.error('choose --retry or --escalate, not both')
    sampling = client.sampling_arguments(args)
    from structured import InvalidOutput, parse_json
    try:
        schema = parse_json(read_input(args.schema, 64 << 10)) if args.schema else None
    except ValueError:
        raise client.ApiError('invalid schema JSON') from None
    if args.schema and not isinstance(schema, dict):
        raise client.ApiError('schema must be an object')
    import verified
    checked = args.candidates != 1 or args.corrections or args.checks or args.evidence or args.integer_vote or args.seed is not None
    if bool(args.checks) != bool(args.sandbox_image) or (args.evidence and not args.schema):
        p.error('--checks needs --sandbox-image; --evidence needs --schema')
    if checked and args.follow_up:
        p.error('--follow-up does not combine with verified solving')
    if checked and sampling:
        p.error('verified solving selects sampling per proposal; explicit sampler overrides are not supported')
    if checked and (args.effort or args.escalate):
        p.error('--effort and --escalate do not combine with verified solving; use --profile and --corrections')
    if checked and (args.retry or sum(bool(x) for x in (args.checks, args.schema, args.integer_vote)) != 1
                    or args.integer_vote and (args.candidates == 1 or args.corrections)):
        p.error('choose checks, a schema or a multi-answer vote; use --corrections rather than --retry')
    session = Session(profile=args.profile or 'auto', drafts=args.drafts, reserve=args.reserve, effort=args.effort,
                      thinking_budget=args.thinking_budget, escalate=args.escalate, stream=args.stream,
                      warn_sampling=bool(sampling) or bool(checked) or not os.environ.get('MODEL'),
                      strict_sampling=args.strict_sampling)
    cache = {}
    if args.cache_session is not None and not args.follow_up:
        from cache_scope import namespace
        cache['cache_salt'] = namespace(args.cache_session)
    verify = validate = vote = None
    try:
        if args.checks:
            spec = qc.parse_json(read_input(args.checks, 65536))
            if not isinstance(spec, dict) or spec.keys() != {'name', 'inputs', 'expected'}:
                raise ValueError
            verify = verified.python_check(args.sandbox_image, **spec)
        if args.evidence:
            spec = parse_json(read_input(args.evidence, 65536))
            if not isinstance(spec, dict) or spec.keys() - {'allowed', 'totals'}:
                raise ValueError
            validate = verified.record_check(spec.get('allowed', {}), spec.get('totals', {}))
        if args.integer_vote:
            vote = verified.integer_vote
    except ValueError:
        raise client.ApiError('invalid public checks or evidence JSON') from None
    if args.checks:
        from code_sandbox import sanity_check
        sanity_check(args.sandbox_image)
    system = None
    if args.system_file:
        from context_select import files
        system, = files([args.system_file]).values()
    sources = None
    if args.source:
        from context_select import files, focused_excerpt
        sources = files(args.source)
        if default_focus and args.follow_up:
            # Only an explicit --focus auto refuses an ambiguous follow-up sequence; the default keeps the order.
            try:
                focused_excerpt(sources, args.question, 'auto')
            except client.ApiError:
                args.focus = None
    elif args.pdf:
        messages = session.append_pdf([], media_input.read_local(args.pdf, media_input.LIMITS['pdf']),
                                      args.question, pages=args.pages, mode=args.pdf_mode or 'auto')
        if args.embedding_model or args.context_budget is not None:
            parts = messages[-1]['content'][:-1]
            if all(part['type']=='text' for part in parts):
                numbers = args.pages or range(1, len(parts)+1)
                sources = {f'page-{n}': part['text'] for n,part in zip(numbers, parts, strict=True)}
            else:
                print('Visual pages present: retaining every selected page.', file=sys.stderr)
    elif args.ocr:
        png = media_input.read_local(args.image[0], media_input.LIMITS['image'])
        if not png.startswith(b'\x89PNG\r\n\x1a\n'):
            raise client.ApiError('expected a PNG')
        if args.region is not None:
            png = media_input.region_png(png, args.region, mime='image/png')
        if args.ocr_engine == 'hybrid':
            from hybrid_ocr import read
            from functools import partial
            if checked and args.strict_sampling:
                session._check_proposals(args.candidates, args.seed)
            ask = partial(session.ask, schema={'type':'array','items':{'type':'string'}}, deferrable=args.background,
                          **sampling, **cache)
            reading = read(png, args.ocr, ask)
            if reading.uncertain:
                raise client.ApiError('unresolved OCR disagreement; inspect the source before using these identifiers')
            text = reading.text
        elif args.ocr_engine == 'rapid':
            from local_models import RapidReader
            text = RapidReader()(png)
        else:
            from ocr_lab import read_local
            text = read_local(png, args.ocr)
        if not text.strip():
            raise client.ApiError('local OCR produced no text')
        content = f'Image transcript (source material):\n{text}\n\nQuestion: {args.question}'
        messages = [{'role': 'user', 'content': content}]
    else:
        messages = [{'role': 'user', 'content': media_input.local_content(args, args.question)}]
    if sources is not None:
        import json
        embed = None
        if args.embedding_model:
            from local_models import Embedder
            embed = Embedder(args.embedding_model)
        messages, selected = session.append_sources([], sources, args.question, budget=args.context_budget or 12000,
                                                    embed=embed, focus=_cli_focus(args, sources))
        print(json.dumps({'sources':list(selected.citations), 'full_fallback':selected.fallback}), file=sys.stderr)
    if system and not args.follow_up:
        messages.insert(0, {'role': 'system', 'content': system})
    try:
        if checked:
            result = session.solve(messages, max_tokens=args.answer_tokens, deferrable=args.background,
                                   schema=schema, validate=validate, verify=verify, vote=vote,
                                   candidates=args.candidates, corrections=args.corrections, seed=args.seed, **cache)
            reply = result.reply
        elif args.follow_up:
            chat = session.conversation(system=system, cache_session=args.cache_session)
            settings = dict(max_tokens=args.answer_tokens, deferrable=args.background, schema=schema, retry=args.retry,
                            **sampling)
            reply = chat.ask(messages[-1]['content'], **settings)
            for question in args.follow_up:
                if _print_reply(reply, args) != client.PASS or not reply.content.strip() or reply.tool_calls:
                    return client.FAIL
                if args.focus:
                    # The file may have changed. Never reuse an old excerpt as the current source.
                    sources = files(args.source)
                    reply, selected = chat.ask_sources(sources, question, focus=_cli_focus(args, sources),
                                                       excerpt_only=True, **settings)
                    print(json.dumps({'sources': list(selected.citations), 'full_fallback': False}), file=sys.stderr)
                else:
                    reply = chat.ask(question, **settings)
        else:
            reply = session.ask(messages, max_tokens=args.answer_tokens, deferrable=args.background, schema=schema,
                                retry=args.retry, **sampling, **cache)
    except (InvalidOutput, verified.Rejected) as exc:
        print(f'smart_client: {client._one_line(exc, None)}', file=sys.stderr)
        return client.FAIL
    return _print_reply(reply, args)


def _print_reply(reply, args):
    print(client.model_output(reply.content))
    if args.effort or args.escalate or args.stream:
        for row in reply.attempts:
            print(client._one_line('smart_client: ' + ', '.join(f'{k} {v}' for k, v in row.items() if v is not None), None),
                  file=sys.stderr)
        total = spent(reply)
        print(client._one_line('smart_client: total ' + ', '.join(f'{k} {v:.2f}' if k == 'seconds' else f'{k} {v}'
                                                                   for k, v in total.items() if v is not None), None),
              file=sys.stderr)
    complete = reply.finish_reason == 'stop' and (not (args.escalate or args.follow_up) or reply.content.strip())
    return client.PASS if complete else client.FAIL


if __name__ == '__main__':
    client.run(main)
