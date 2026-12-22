"""Compare signed exports on a dedicated, idle loopback service, one at a time."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile

import bootstrap
import branches
from checkpoint import ASSISTANT, TARGET
from prepare import configure
from profiles import MAX_ACTIVE, PROFILES
from receipts import write_receipt
import sampling_policy
import service


MODES = ('decode', 'prefill', 'cache', 'reasoning', 'schema', 'schema-suite', 'quality')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--profiles', default='control,fixed32', help='comma-separated; repeats are allowed for A/B/A')
    parser.add_argument('--modes', default='decode', help=', '.join(MODES))
    parser.add_argument('--clients', default='1,4', help='comma-separated simultaneous clients for decode')
    parser.add_argument('--cache-clients', type=int, choices=range(1, MAX_ACTIVE + 1), default=1,
                        help='clients competing with the retained prefix during cache exercise')
    parser.add_argument('--reps', default=3, type=int)
    parser.add_argument('--tokens', default=320, type=int, help='decode token ceiling')
    parser.add_argument('--answer-tokens', type=int, help='override the other modes’ answer ceilings')
    parser.add_argument('--sizes', default='8192,32768,131072', help='prompt lengths for cache, prefill and long-context QA')
    parser.add_argument('--seed', default=9187, type=int)
    parser.add_argument('--quick-quality', action='store_true')
    sampling_policy.add_arguments(parser)
    parser.add_argument('--scheduler-detail', action='store_true', help='collect additional per-burst decode counters')
    parser.add_argument('--no-scheduler-cost-cache', action='store_true',
                        help='isolate launches from previously measured Helios graph durations')
    parser.add_argument('--runtime', choices=(bootstrap.VERSION, '0.7.8'), default=bootstrap.VERSION,
                        help='runtime only; 0.7.8 requires FLARE_BIN and PREPARE=0')
    parser.add_argument('--output', type=Path, help='new private directory (default work/matrix-*)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.runtime != bootstrap.VERSION and (not os.getenv('FLARE_BIN') or os.getenv('PREPARE') != '0'):
        parser.error('runtime comparison requires an explicit FLARE_BIN and PREPARE=0')
    args.profiles = args.profiles.split(',')
    if args.runtime != bootstrap.VERSION and any(name in (*branches.ASYNC, 'tree-context') for name in args.profiles):
        parser.error('async tree masks require the pinned Helios runtime')
    args.sampling = sampling_policy.parameters(parser, args)
    if (args.sampling.get('top_k', 64) != 64 or args.sampling.get('top_p', .95) != .95) and set(args.profiles) != {'sampling'}:
        parser.error('non-default --top-k or --top-p requires --profiles sampling')
    args.modes = args.modes.split(',')
    args.clients = args.clients.split(',')
    if args.scheduler_detail and 'decode' not in args.modes:
        parser.error('--scheduler-detail requires decode')
    if not all(name in PROFILES for name in args.profiles):
        parser.error('profiles: ' + ', '.join(PROFILES))
    if len(set(args.modes)) != len(args.modes) or not set(args.modes) <= set(MODES):
        parser.error('choose unique modes: ' + ', '.join(MODES))
    if len(set(args.clients)) != len(args.clients) or not all(c in ('1', '2', '3', '4') for c in args.clients):
        parser.error('clients must be distinct integers 1..4')
    if not 1 <= args.reps <= 100 or not 1 <= args.tokens <= 65536 or not 0 <= args.seed <= 2**31 - 4096:
        parser.error('reps must be 1..100, tokens 1..65536 and seed a nonnegative 31-bit integer with room for repetitions')
    if args.answer_tokens is not None and not 1 <= args.answer_tokens <= 65536:
        parser.error('answer-tokens must be 1..65536')
    sizes = args.sizes.split(',')
    if len(set(sizes)) != len(sizes) or not all(s.isascii() and s.isdigit() and 1024 <= int(s) < 262144 for s in sizes):
        parser.error('sizes must be distinct integers 1024..262143')
    if os.getenv('FLARE_CORE') or os.getenv('HOST', '127.0.0.1') != '127.0.0.1':
        parser.error('the matrix requires named cores and a dedicated loopback listener; unset FLARE_CORE and HOST')
    capacity = min(PROFILES[name].slots for name in args.profiles)
    parallel = os.getenv('PARALLEL', str(capacity))
    if parallel not in {str(n) for n in range(1, capacity + 1)}:
        parser.error(f'PARALLEL must be in 1..{capacity} for the selected profiles')
    args.parallel = int(parallel)
    if (('decode' in args.modes and max(map(int, args.clients)) > args.parallel)
            or ('cache' in args.modes and args.cache_clients > args.parallel)):
        parser.error('requested clients exceed PARALLEL')
    args.dry_run |= os.environ['DRY_RUN'] == '1'
    return args


@contextmanager
def session(plan, state, lock, *, trace=False):
    record = state / 'service.json'
    with service.owned_process(record) as active:
        if active:
            raise service.LaunchError('a managed service is already running; stop it before benchmarking')
    configure(state)
    child, snapshot = service.start(plan, state, record, None, lock.fileno(), trace=trace)
    try:
        # This is our unreaped child. Do not rediscover it from mutable on-disk state.
        _, _, command, _ = service.recorded_identity(record, snapshot)
        yield child, Path(command[2])
    finally:
        child.terminate()
        try:
            child.wait(timeout=plan.stop_timeout)
        except subprocess.TimeoutExpired:
            raise service.LaunchError(f'Flare still draining after {plan.stop_timeout}s; state retained') from None
        service.discard_record(record, snapshot)


def workloads(args, disk):
    for mode in args.modes:
        common = ['--reps', str(args.reps), '--seed', str(args.seed)]
        if mode == 'decode':
            for clients in args.clients:
                yield f'decode-c{clients}', ['--mode', mode, '--clients', clients, '--tokens', str(args.tokens),
                                             *(['--scheduler-detail'] if args.scheduler_detail else []), *common]
            continue
        if args.answer_tokens:
            common.extend(['--tokens', str(args.answer_tokens)])
        if mode == 'quality':
            yield mode, [*common, *(['--quick'] if args.quick_quality else ['--sizes', args.sizes])]
        else:
            if mode in ('prefill', 'cache'):
                common.extend(['--sizes', args.sizes])
            if mode == 'cache':
                common.extend(['--clients', str(args.cache_clients)])
            yield mode, ['--mode', mode, *common]
    if disk and 'cache' in args.modes:
        # Restart last, so no other workload can touch the private restore namespace.
        tag = secrets.token_hex(32)
        for phase in ('prime', 'restore'):
            yield phase, ['--mode', 'cache', '--cache-phase', phase, '--cache-id', tag,
                          '--sizes', args.sizes, '--seed', str(args.seed), '--reps', str(args.reps),
                          *(['--tokens', str(args.answer_tokens)] if args.answer_tokens else [])]


def measure(args, output, state, lock, results):
    for index, name in enumerate(args.profiles, 1):
        plan = service.options('start', ['--profile', name, '--parallel', str(args.parallel)])
        plan.runtime_version = args.runtime
        plan.no_scheduler_cost_cache = args.no_scheduler_cost_cache
        jobs = list(workloads(args, plan.disk != '0'))
        for _, flags in jobs:
            for parameter, value in args.sampling.items():
                flags.extend(['--' + parameter.replace('_', '-'), str(value)])
        if args.dry_run:
            print(f'{index}: {name} ({plan.profile.fingerprint()[:12]}) parallel={plan.parallel} '
                  f'runtime={args.runtime} cost_cache={not args.no_scheduler_cost_cache} '
                  f'sampling={args.sampling or "default"} '
                  + ', '.join(label for label, _ in jobs))
            continue
        # Only the prime/restore pair should ever share disk state across launches.
        cache = tempfile.TemporaryDirectory(dir=state, prefix='matrix-cache-') if plan.disk != '0' else nullcontext()
        with cache as directory:
            if directory:
                plan.cache_dir = Path(directory)
            for restart in (False, True):
                batch = [(label, flags) for label, flags in jobs if (label == 'restore') == restart]
                if not batch:
                    continue
                with session(plan, state, lock) as (child, core):
                    with core.open('rb') as f:
                        digest = hashlib.file_digest(f, 'sha256').hexdigest()
                    for label, flags in batch:
                        if child.poll() is not None:
                            raise service.LaunchError(f'{name}: Flare exited before {label}')
                        receipt = output / f'{index:02}-{name}-{label}.json'
                        script = 'qualify' if label == 'quality' else 'benchmark'
                        if label == 'quality':
                            flags.extend(['--profile', 'speculative' if plan.profile.drafts else 'native'])
                        print(f'[{index}/{len(args.profiles)}] {name}: {label}', flush=True)
                        command = [sys.executable, '-EBs', str(Path(__file__).with_name(script + '.py')),
                                   *flags, '--receipt', str(receipt)]
                        row = dict(profile=name, index=index, workload=label, export=plan.profile.fingerprint(),
                                   manifest_sha256=digest, flags=plan.profile.flags(), adaptive=plan.profile.adaptive,
                                   memory=plan.memory, disk=plan.disk, slots=plan.parallel, kv_tokens=plan.context,
                                   checkpoint_work_percent=plan.checkpoint_work,
                                   runtime_version=plan.runtime_version, scheduler_cost_cache=not plan.no_scheduler_cost_cache,
                                   receipt=None, status=None)
                        results.append(row)
                        try:
                            row['status'] = subprocess.run(command, env=dict(os.environ, FLARE_PROFILE=name)).returncode
                        finally:
                            if receipt.is_file():
                                row['receipt'] = receipt.name
                        if child.poll() is not None:
                            row['service_exited'] = True
                            raise service.LaunchError(f'{name}: Flare exited during {label}')


def run(args, output, state, lock):
    results = []
    complete = False
    try:
        measure(args, output, state, lock, results)
        complete = True
    finally:
        if not args.dry_run:
            write_receipt(output / 'index.json', dict(target=TARGET.revision, assistant=ASSISTANT.revision,
                          hyperflare=bootstrap.HYPERFLARE, recipe=bootstrap.RECIPES, complete=complete, results=results))
    return int(any(row['status'] != 0 or not row['receipt'] for row in results))


def main():
    args = parse_args()
    state = Path(os.environ['STATE_DIR'])
    if args.dry_run:
        return run(args, None, state, None)
    with service.locked_state(state) as lock:
        if args.output:
            output = args.output.resolve()
            output.mkdir(mode=0o700, parents=True, exist_ok=False)
        else:
            work = bootstrap.PROJECT / 'work'
            work.mkdir(mode=0o700, exist_ok=True)
            output = Path(tempfile.mkdtemp(dir=work, prefix='matrix-'))
        print(f'Receipts: {output}', flush=True)
        return run(args, output, state, lock)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except (service.LaunchError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f'Matrix: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
