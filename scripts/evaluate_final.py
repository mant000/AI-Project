"""Frozen exact-work final evaluation with atomic resumable chunks.

Arithmetic programs run in bounded subprocesses. Every failed route is flagged
and receives the same predeclared NN fallback. This command does not implement
wall-clock quality curves or external solvers, and rejects protocols claiming
them. It never changes or selects frozen programs from final results.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

from prepare_final_inputs import (CODE, atomic_json, digest, normalized_programs,
                                 read, require, signature, stamp, verify_freeze)
from tsp.data import distances, length, validate_tour
from tsp.programs import compile_rule
from tsp.solver import create_state, nearest_neighbor, run


def matrix_state(coords, seed, convention, mode='gls'):
    """Initialize every solver cache on the same objective, including TSPLIB.

The existing engine initializes on continuous distances. Replace the matrix,
NN route and both cost caches before the first 2-opt/penalty operation. PCG64
consumes exactly the same initial start-city draw as create_state.
"""
    xy = np.asarray(coords, dtype=float)
    require(xy.ndim == 2 and xy.shape[1] == 2 and 4 <= len(xy) <= 500 and np.isfinite(xy).all(),
            'Solver inputs must contain 4..500 finite coordinate pairs')
    s = create_state(xy, seed, mode=mode)
    d = distances(coords, convention)
    tour = nearest_neighbor(d, int(np.random.default_rng(seed).integers(len(d))))
    s.update(distance=d, tour=tour, best_tour=tour.copy(),
             current_length=length(tour, d), best_length=length(tour, d))
    require(s['delta_evaluations'] == s['moves'] == s['penalty_events'] == 0 and
            s['lambda_'] == 0 and not s['needs_penalty'], 'Initialization has already performed work')
    return s


def independently_reprice(coords, tour, convention):
    """Recompute a route using scalar hypot, independent of the solver matrix."""
    validate_tour(tour, len(coords))
    require(convention in {'continuous_euclidean', 'tsplib_euc_2d'}, 'Unknown distance objective')
    terms = []
    for i, a in enumerate(tour):
        b = tour[(i + 1) % len(tour)]
        value = math.hypot(float(coords[a][0]) - float(coords[b][0]),
                           float(coords[a][1]) - float(coords[b][1]))
        terms.append(math.floor(value + .5) if convention == 'tsplib_euc_2d' else value)
    return math.fsum(terms)


def route_record(item, seed, method, state, started, cpu, failed=False, error=None):
    tour = state['best_tour'].tolist()
    actual = independently_reprice(item['coords'], tour, item['distance_convention'])
    require(abs(actual - state['best_length']) <= 1e-9 * max(1., abs(actual)), 'Independent route cost mismatch')
    reference = float(item['reference_length'])
    require(reference > 0 and np.isfinite(reference), 'Invalid prepared reference cost')
    return dict(instance_id=item['instance_id'], source=item['source'], group=item['group'],
        nodes=int(item['nodes']), seed=seed, method=method['id'], kind=method['kind'],
        program_sha256=method.get('program_sha256'), aliases=method['aliases'],
        distance_convention=item['distance_convention'], reference_length=reference,
        original_length=actual, gap_percent=100. * (actual / reference - 1.), best_tour=tour,
        delta_evaluations=state['delta_evaluations'], penalty_events=state['penalty_events'],
        solver_failed=failed, fallback='nn' if failed else None, error=error,
        independently_repriced=True, wall_seconds=time.perf_counter() - started,
        cpu_seconds=time.process_time() - cpu)


def solve_one(item, seed, method, cfg):
    """Apply exact work on the declared matrix and flag any predeclared fallback."""
    started, cpu = time.perf_counter(), time.process_time()
    try:
        state = matrix_state(item['coords'], seed, item['distance_convention'],
                             mode='two_opt' if method['kind'] == 'two_opt' else 'gls')
        n = int(item['nodes'])
        require(n == len(item['coords']) and 4 <= n <= 500, 'Unsupported instance dimension')
        budget = cfg['exact_work_sweeps'] * n * (n - 3) // 2
        if method['kind'] != 'nn':
            rule = compile_rule(method['expression']) if method['kind'] == 'program' else None
            run(state, budget, rule=rule)
        if method['kind'] in {'program', 'native_gls'}:
            require(state['delta_evaluations'] == budget, 'GLS did not consume its exact work budget')
        result = route_record(item, seed, method, state, started, cpu)
        result['requested_delta_evaluations'] = 0 if method['kind'] == 'nn' else budget
        return result
    except Exception:
        error = traceback.format_exc()
        fallback = matrix_state(item['coords'], seed, item['distance_convention'])
        result = route_record(item, seed, method, fallback, started, cpu, failed=True, error=error)
        result['requested_delta_evaluations'] = (0 if method['kind'] == 'nn' else
            cfg['exact_work_sweeps'] * int(item['nodes']) * (int(item['nodes']) - 3) // 2)
        return result


def worker(request):
    """Execute a bounded chunk; limits are process limits on Linux."""
    cfg = request['config']
    if os.name != 'nt':
        import resource
        memory = int(cfg.get('worker_address_space_gib', 2) * 1024 ** 3)
        cpu_limit = int(cfg.get('worker_cpu_limit_seconds', 300))
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 ** 2,) * 2)
    begin, cpu = time.perf_counter(), time.process_time()
    records = [solve_one(item, seed, request['method'], cfg)
               for item in request['items'] for seed in cfg['solver_seeds']]
    return dict(status='completed', records=records, wall_seconds=time.perf_counter() - begin,
                cpu_seconds=time.process_time() - cpu)


def execute_chunk(request):
    """Enforce a wall timeout; preserve failures and charge all attempts."""
    begin = time.perf_counter()
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[name] = '1'
    try:
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
            input=json.dumps(request, allow_nan=False), capture_output=True, text=True,
            timeout=request['config'].get('worker_wall_timeout_seconds', 360), env=env)
        require(proc.returncode == 0, f'Worker exit {proc.returncode}: {proc.stderr[-4000:]}')
        result = json.loads(proc.stdout)
        require(result.get('status') == 'completed', 'Invalid worker completion')
        result['worker_stderr'] = proc.stderr
    except Exception:
        error = traceback.format_exc()
        records = []
        for item in request['items']:
            for seed in request['config']['solver_seeds']:
                started, cpu = time.perf_counter(), time.process_time()
                state = matrix_state(item['coords'], seed, item['distance_convention'])
                records.append(route_record(item, seed, request['method'], state, started, cpu,
                                            failed=True, error=error))
        result = dict(status='completed', records=records, worker_failed=True, error=error,
                      cpu_seconds=None, wall_seconds=time.perf_counter() - begin)
    result['subprocess_wall_seconds'] = time.perf_counter() - begin
    return result


def verify_chunk(result, request):
    """Check identity/seed coverage and reprice worker routes in the parent too."""
    rows = result['records']
    expected = {(i['instance_id'], seed): i for i in request['items'] for seed in request['config']['solver_seeds']}
    require(len(rows) == len(expected), 'Chunk route count mismatch')
    actual_keys = set()
    for row in rows:
        key = (row['instance_id'], row['seed'])
        require(key in expected and key not in actual_keys, 'Chunk identity/seed mismatch')
        actual_keys.add(key)
        item = expected[key]
        require(row['method'] == request['method']['id'] and row['aliases'] == request['method']['aliases'], 'Chunk method mismatch')
        require(row['distance_convention'] == item['distance_convention'], 'Chunk objective mismatch')
        require(row['reference_length'] == item['reference_length'], 'Chunk reference mismatch')
        actual = independently_reprice(item['coords'], row['best_tour'], item['distance_convention'])
        require(abs(actual - row['original_length']) <= 1e-9 * max(1., abs(actual)), 'Parent route repricing failed')
        require(abs(row['gap_percent'] - 100 * (actual / item['reference_length'] - 1)) < 1e-8, 'Gap mismatch')
        require(type(row['solver_failed']) is bool, 'Missing explicit solver failure flag')
        if row['solver_failed']:
            require(row['fallback'] == 'nn' and row['error'], 'Unmarked fallback')
        else:
            n = int(item['nodes'])
            budget = request['config']['exact_work_sweeps'] * n * (n - 3) // 2
            require(row['delta_evaluations'] <= budget, 'Work budget exceeded')
            if request['method']['kind'] in {'program', 'native_gls'}:
                require(row['delta_evaluations'] == budget, 'Completed GLS work mismatch')


def collect_methods(freeze):
    programs, aliases = normalized_programs(freeze)
    methods = [dict(id='program-' + key, kind='program', expression=p['expression'], program_sha256=key,
                    aliases=[a for a in aliases if a['program_sha256'] == key]) for key, p in sorted(programs.items())]
    methods += [dict(id=name, kind=name, aliases=[dict(alias=name)])
                for name in freeze['protocol']['traditional_baselines']]
    return methods


@contextmanager
def output_lock(output):
    """OS advisory lock releases automatically if the coordinator crashes."""
    path = Path(output) / 'run.lock'
    stream = path.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        stream.close()


def evaluate_items(items, freeze, output, identity, workers=1):
    """Shared synthetic-test/production driver; caller validates prepared data."""
    cfg = freeze['protocol']
    require(type(workers) is int and 1 <= workers <= cfg.get('max_workers', 1), 'Worker count exceeds frozen maximum')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    methods = collect_methods(freeze)
    ordering = np.random.default_rng(cfg['schedule_seed']).permutation(len(items))
    ordered = [items[int(i)] for i in ordering]
    chunks = [ordered[i:i + cfg['chunk_instances']] for i in range(0, len(ordered), cfg['chunk_instances'])]
    schedule = dict(identity=identity, methods=methods, config=cfg, workers=workers,
                    chunks=[[r['instance_id'] for r in chunk] for chunk in chunks],
                    python=sys.version, numpy=np.__version__, threads=1,
                    timing_scope='Concurrent exact-work observations; not matched wall-clock budget experiments')
    with output_lock(out):
        path = out / 'schedule_frozen.json'
        if path.exists():
            require(read(path) == schedule, 'Resume schedule/environment changed')
        else:
            atomic_json(path, schedule)
        attempt = str(uuid.uuid4())
        begin = time.perf_counter()
        tasks, results = [], []
        for index, chunk in enumerate(chunks):
            rotation = index % len(methods)
            for method in methods[rotation:] + methods[:rotation]:
                request = dict(config=cfg, method=method, items=chunk)
                target = out / 'chunks' / f'{index:05d}-{method["id"]}.json'
                if target.exists():
                    old = read(target)
                    require(old['request_sha256'] == signature(request), 'Completed chunk inputs changed')
                    require(old['status'] == 'completed' and old['result_sha256'] == signature(old['result']), 'Completed chunk changed')
                    verify_chunk(old['result'], request)
                    results.append((target, old['result']))
                else:
                    tasks.append((target, request))
        atomic_json(out / 'attempts' / (attempt + '.json'), dict(at_utc=stamp(), status='started',
            pending_chunks=len(tasks), completed_chunks=len(results), pid=os.getpid(), attempt=attempt))
        def execute(task):
            target, request = task
            started_path = target.with_suffix('.started.json')
            lost_attempt = read(started_path) if started_path.exists() else None
            atomic_json(started_path, dict(attempt=attempt, at_utc=stamp(), request_sha256=signature(request),
                previous_interrupted_attempt=lost_attempt))
            result = execute_chunk(request)
            verify_chunk(result, request)
            atomic_json(target, dict(status='completed', at_utc=stamp(), attempt=attempt,
                request_sha256=signature(request), result_sha256=signature(result), result=result))
            return target, result
        # Every worker handles at most chunk_instances <=500-node originals;
        # workers defaults to one and can only increase to the frozen maximum.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(execute, task) for task in tasks]
            for future in as_completed(futures):
                target, result = future.result()
                results.append((target, result))
                print(json.dumps(dict(chunk=target.name, status='saved',
                    failures=sum(r['solver_failed'] for r in result['records']))), flush=True)
        records = [r for _, result in results for r in result['records']]
        completion = dict(status='completed', at_utc=stamp(), identity=identity,
            original_instances=len(items), unique_methods=len(methods), aliases=freeze['aliases'],
            solver_seeds=cfg['solver_seeds'], records=len(records), failures=sum(r['solver_failed'] for r in records),
            completed_chunks=len(results), chunks_sha256={p.relative_to(out).as_posix(): digest(p) for p, _ in sorted(results)},
            all_routes_independently_repriced=True, no_method_selection_from_final=True,
            external_baselines_completed=False, wall_clock_budget_comparison_completed=False,
            current_attempt_wall_seconds=time.perf_counter() - begin)
        atomic_json(out / 'completed.json', completion)
        atomic_json(out / 'attempts' / (attempt + '.json'), dict(at_utc=stamp(), status='completed', attempt=attempt,
            evaluated_chunks=len(tasks), reused_chunks=len(results) - len(tasks),
            wall_seconds=time.perf_counter() - begin))
        return completion


def evaluate(prepared, freeze_path, output, workers=1):
    freeze = read(freeze_path)
    cfg, _, _ = verify_freeze(freeze)
    prepared = Path(prepared)
    proof = read(prepared / 'completed.json')
    require(proof.get('status') == 'completed' and proof['freeze_sha256'] == digest(freeze_path), 'Prepared freeze mismatch')
    data = prepared / 'instances.jsonl'
    require(digest(data) == proof['data_sha256'], 'Prepared data hash mismatch')
    items = [json.loads(line) for line in data.read_text(encoding='utf-8').splitlines()]
    require(len(items) == cfg['instances'] == proof['original_instances'], 'Final instance count mismatch')
    require(len({i['instance_id'] for i in items}) == len(items), 'Duplicate final instance IDs')
    result = evaluate_items(items, freeze, output, dict(freeze_sha256=digest(freeze_path),
        prepared_data_sha256=digest(data)), workers)
    verify_freeze(freeze)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan=False))
        return
    if any(value is None for value in (args.prepared, args.freeze, args.output)):
        parser.error('--prepared, --freeze and --output are required')
    result = evaluate(args.prepared, args.freeze, args.output, args.workers)
    print(json.dumps(dict(status=result['status'], records=result['records'], failures=result['failures'])))


if __name__ == '__main__':
    main()
