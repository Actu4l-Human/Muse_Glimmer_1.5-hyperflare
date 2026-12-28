"""Opt into a signed range within Glimmer's existing 64-entry sparse sampler."""
import single_user


INPUTS = ('sampling_policy.py',)
MIN_TOP_P = 0.01
MAX_K = 64


def add_arguments(parser):
    parser.add_argument('--top-k', type=int, help='sampling export: 1..64 (default: 64)')
    parser.add_argument('--top-p', type=float, help='sampling export: 0.01..1 (default: 0.95)')


def parameters(parser, args):
    values = {}
    if args.top_k is not None:
        if not 1 <= args.top_k <= MAX_K:
            parser.error('--top-k must be 1..64')
        values['top_k'] = args.top_k
    if args.top_p is not None:
        if not MIN_TOP_P <= args.top_p <= 1:
            parser.error('--top-p must be 0.01..1')
        values['top_p'] = args.top_p
    return values


def build(site, stage):
    source, target = site / 'hyperflare_recipes', stage / 'hyperflare_recipes'
    single_user.build('solo', source, target)
    path = single_user.GLIMMER / 'recipe.py'
    recipe = single_user._replace((source / path).read_text(), 'Recipe, SamplingDefaults\n',
                                  'Recipe, SamplingDefaults, SamplingRange\n')
    # bounded_vocabulary_top_k keeps the same 64-entry kernels for the whole range.
    recipe = single_user._replace(recipe, 'SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)',
                                  f'''SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64, ranges={{
        "top_k": SamplingRange(1, {MAX_K}), "top_p": SamplingRange({MIN_TOP_P}, 1.0),
    }})''')
    (target / path).write_text(recipe)
