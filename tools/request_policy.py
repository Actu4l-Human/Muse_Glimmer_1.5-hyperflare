"""Opt-in request routing; no case IDs, expected answers or model calls enter the decision."""
import re

PROFILES = {'instant': (None, 0), 'light': ('low', 128), 'standard': ('low', 256), 'balanced': ('low', 512),
            'extended': ('high', 1024), 'reasoning': ('high', 2048), 'deep': ('high', 8192), 'maximum': ('xhigh', 16384)}
ROUTERS = ('auto', 'auto-v2', 'adaptive')

# The pinned chat template accepts exactly these efforts.
EFFORTS = ('off', 'low', 'high', 'xhigh')
MAX_WIRE_BUDGET = 2 ** 32 - 1
MAX_OUTPUT_TOKENS = 2 ** 31 - 1
# Reasoning allowance each effort gets when the caller names none; they equal the balanced, reasoning and maximum profiles.
EFFORT_BUDGETS = {'off': 0, 'low': 512, 'high': 2048, 'xhigh': 16384}
MAX_ESCALATIONS = 2

# Signals are instructions and structure, never language alone, benchmark IDs, answers or prior grades.
_MATH = re.compile(r'\$[^$\n]{1,500}\$|\\(?:frac|sum|sqrt|begin|log|binom)\b|'
                   r'\b(?:polynomial|permutation|probability|integral|residue|divisible|factorial|'
                   r'combinator|theorem|inequalit|prove\b|determinant|integer solutions?|'
                   r'уравнени|многочлен|остаток|целых чисел|вероятност|перестанов|докаж)', re.I)
_FILES = re.compile(r'[\w./-]+\.(?:py|js|ts|java|go|rs|zig|cpp|sh|rb|c|h|toml|yaml|json)\b', re.I)
_REPAIR = re.compile(r'\b(?:repair|fix|patch|refactor|debug|migrate|измен|исправ|почин|отлад)', re.I)
_MANY = re.compile(r'\b(?:multi[- ]file|(?:two|several|multiple|both) (?:files|modules)|'
                   r'(?:нескольк\w*|двух|оба|обоих) (?:файл|модул))', re.I)
_STEPS = re.compile(r'\b(?:then|after|before|retry|recover|first|step|subsequent|'
                  r'потом|затем|сначала|после|шаг|повтор)', re.I)


def resolve(policy, messages, *, tools=None, response_format=None):
    if policy in PROFILES:
        return policy
    if policy not in ROUTERS:
        raise ValueError('unknown reasoning policy')
    initial = select_profile(messages, tools=tools, response_format=response_format)
    if policy == 'auto':
        return initial
    adaptive = policy == 'adaptive'
    # Scan recent instructions, not bulk code, media bytes, tool output or the whole long history.
    for message in reversed(messages):
        if message['role'] != 'user':
            continue
        content = message.get('content') or ''
        if isinstance(content, list):
            if any(p.get('type') in ('file', 'image_url', 'video_url', 'input_image', 'input_file') for p in content):
                return 'balanced'
            content = '\n'.join(p.get('text', '') for p in content)
        text = content if len(content) <= 6000 else content[:3000] + '\n' + content[-3000:]
        if tools and (len(tools) > 1 and (_STEPS.search(text) or len(content) >= 300)
                      or any(m['role'] == 'tool' for m in messages)):
            return 'standard' if adaptive else 'balanced'
        if _REPAIR.search(text) and (_MANY.search(text) or len(set(_FILES.findall(text))) >= 2):
            return 'extended' if adaptive else 'balanced'
        if _MATH.search(text):
            return 'extended' if adaptive else 'balanced'
        if adaptive and initial == 'balanced' and len(content) < 12000:
            return 'standard'
        if adaptive and (_REPAIR.search(text) or re.search(r'\b(?:calculate|compute|evaluate|вычисл|посчита)', text, re.I)):
            return 'light'
        break
    return initial


def select_profile(messages, *, tools=None, response_format=None):
    """Balance structured extraction, media and substantial reading; avoid reasoning on ordinary tool traffic."""
    if response_format and response_format.get('type') in ('json_schema', 'json_object'):
        return 'balanced'
    chars = 0
    for message in reversed(messages):
        if message['role'] != 'user':
            continue
        content = message.get('content') or ''
        if isinstance(content, list):
            if any(part.get('type') in ('image_url', 'file', 'video_url', 'input_image', 'input_file') for part in content):
                return 'balanced'
            texts = (p.get('text', '') for p in content)
        else:
            texts = (content,)
        if not tools:
            for text in texts:
                chars += len(text)
                if chars >= 12000 or re.search(r'\bjson\b', text, re.I):
                    return 'balanced'
    return 'instant'


def wire_reasoning(effort, budget=None):
    """The chat fields for one effort, validated before any network use: {thinking, [reasoning_effort],
    [thinking_token_budget]}. A budget is optional here (None sends no cap) and meaningless with effort off."""
    if effort not in EFFORTS:
        raise ValueError('effort must be one of ' + ', '.join(EFFORTS))
    if budget is not None and (type(budget) is not int or not 1 <= budget <= MAX_WIRE_BUDGET):
        raise ValueError('thinking budget must be a whole number from 1 to 4294967295')
    if effort == 'off':
        if budget is not None:
            raise ValueError('a thinking budget needs effort low, high or xhigh')
        return {'thinking': False}
    settings = {'thinking': True, 'reasoning_effort': effort}
    if budget is not None:
        settings['thinking_token_budget'] = budget
    return settings


def reasoning(profile, answer_tokens, *, reserve=0, effort=None, budget=None):
    """Helios max_tokens counts reasoning and answer together. Only legacy answer-only servers use reserve > 0.

    An explicit effort replaces the profile; its budget defaults to the preset for that effort."""
    if effort is None:
        if budget is not None:
            raise ValueError('a thinking budget needs an explicit effort')
        effort, default = PROFILES[profile]
        effort, budget = effort or 'off', default or None
    elif budget is None:
        budget = EFFORT_BUDGETS.get(effort) or None
    if type(answer_tokens) is not int or answer_tokens <= 0 or type(reserve) is not int or reserve < 0:
        raise ValueError('need a positive answer allowance and a non-negative reserve')
    settings = wire_reasoning(effort, budget)
    cap = settings.get('thinking_token_budget', 0)
    if reserve and cap and reserve <= cap:
        raise ValueError('legacy reserve must have room for the reasoning close')
    # Helios injects one more completion token when it closes reasoning at the cap.
    total = answer_tokens if reserve or not cap else answer_tokens + cap + 1
    if total > MAX_OUTPUT_TOKENS:
        raise ValueError('combined generation limit cannot exceed 2147483647 tokens')
    settings['max_tokens'] = total
    return settings


def check_escalation_limit(steps):
    if type(steps) is not int or not 0 <= steps <= MAX_ESCALATIONS:
        raise ValueError(f'escalation steps must be 0 to {MAX_ESCALATIONS}')


def escalation_ladder(effort, budget, steps, *, fixed_budget=False):
    """The starting effort, then up to `steps` higher efforts. An explicit cap applies to every attempt."""
    check_escalation_limit(steps)
    rank = EFFORTS.index(effort or 'off')
    ladder = [(EFFORTS[rank], budget)]
    for higher in EFFORTS[rank + 1:rank + 1 + steps]:
        ladder.append((higher, budget if fixed_budget else max(EFFORT_BUDGETS[higher], budget)))
    return ladder


def escalation_reason(reply, check=None):
    """Why a finished reply warrants another, higher attempt, else None. Only a turn that produced no visible answer
    and no tool call qualifies, or one a caller's own check refuses. A reply with tool calls is never re-run, so a
    call proposed once cannot be proposed (or executed by a caller) twice; neither is a visible answer that merely
    ran out of room, which more reasoning would not lengthen."""
    if reply.tool_calls or reply.finish_reason == 'tool_calls':
        return None
    if not reply.content.strip():
        if reply.finish_reason == 'length':
            return 'truncated-before-answer'
        return 'empty' if reply.finish_reason == 'stop' else None
    if reply.finish_reason == 'stop' and check is not None and check(reply) is not None:
        return 'rejected'
    return None
