"""Freeze and replay equal measured-CPU-cost screening of a shared rule pool.

This is an offline measured-cost replay, not a hard real-time scheduler. Solver
service CPU includes initialization, compilation, restoration, tour validation
and repricing. F also pays for every state-bank construction it uses. Cached
measurements are charged anew in each arm/seed/budget; the full experimental
measurement cost is reported separately. Filesystem/orchestration and sorting
overheads are separately reported and excluded equally from both CPU budgets.
Evaluation inputs are not opened until selections_frozen.json is on disk.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from state_feedback import collect_states, intervene
from tsp.data import coordinate_hash, length, validate_tour
from tsp.programs import canonical_program, compile_rule
from tsp.solver import create_state, run


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    """Replace a record atomically so interrupted writes cannot become evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def output_lock(output):
    """One writer per output; kernel locks release automatically after crashes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    handle = (output/'run.lock').open('a+b')
    locked = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another process holds this screening output: '+str(output)) from exc
        locked = True
        yield
    finally:
        if locked:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def source_hashes():
    paths = ['scripts/run_pool_screening.py', 'scripts/analyze_pool_screening.py',
             'scripts/state_feedback.py', 'src/tsp/solver.py',
             'src/tsp/programs.py', 'src/tsp/data.py']
    return {p: digest(CODE / p) for p in paths}


def freeze_or_check(path, record):
    """Resumes must keep every protocol/input/source identity unchanged."""
    if Path(path).exists():
        old = read(path)
        if old['identity'] != record['identity']:
            raise ValueError('Frozen identity changed; use a new output directory: ' + str(path))
        return old
    write(path, record)
    return record


def balanced_prefix(items, per_size):
    sizes = sorted({int(x['nodes']) for x in items})
    groups = {n: sorted([x for x in items if int(x['nodes']) == n],
                        key=lambda x: x['instance_id'])[:per_size] for n in sizes}
    if len(sizes) != 2 or any(len(v) != per_size for v in groups.values()):
        raise ValueError('Expected two balanced instance sizes')
    return [groups[n][i] for i in range(per_size) for n in sizes]


def ordered_pairs(items, seed):
    rng = np.random.default_rng(seed)
    groups = []
    for n in sorted({int(x['nodes']) for x in items}):
        group = sorted([x['instance_id'] for x in items if int(x['nodes']) == n])
        groups.append([group[int(i)] for i in rng.permutation(len(group))])
    if len(groups) != 2 or len(groups[0]) != len(groups[1]):
        raise ValueError('Screening orders need equally sized strata')
    return [list(x) for x in zip(*groups)]


def cache_path(output, role, mode, item_id, program_sha=None, seed=None):
    key = hashlib.sha256(item_id.encode()).hexdigest()[:24]
    return Path(output) / 'measurements' / role / mode / (program_sha or 'shared') / f'{key}-{seed}.json'


def measure(job):
    """One fixed-work solver service; preserve failures and their consumed CPU.

    The arithmetic grammar and delta-work bound restrict each task. No OS
    wall-time or memory kill is claimed here; the host cap is checked between
    batches so all completed service costs survive an interruption boundary.
    """
    mode, item, program, seed, cfg, states = job
    start, cpu = time.perf_counter(), time.process_time()
    result = dict(mode=mode, instance_id=item['instance_id'], nodes=item['nodes'],
                  program_sha256=program['program_sha256'] if program else None,
                  solver_seed=seed)
    try:
        if mode == 'bank':
            bank = list(collect_states(item, cfg))
            expected = len(cfg['trajectory_expressions']) * len(cfg['state_work_fractions'])
            if len(bank) != expected:
                raise ValueError(f'Missing fixed state boundary: {len(bank)} != {expected}')
            result.update(status='ok', states=bank)
        elif mode == 'endpoint':
            state = create_state(item['coords'], seed)
            cap = int(cfg['delta_budget_by_nodes'][str(item['nodes'])])
            run(state, cap, compile_rule(program['expression']))
            validate_tour(state['best_tour'], item['nodes'])
            value = length(state['best_tour'], state['distance'])
            if state['delta_evaluations'] != cap:
                raise ValueError('Solver did not complete frozen work budget')
            result.update(status='ok', best_tour=state['best_tour'].tolist(),
                          original_length=value, delta_evaluations=cap,
                          gap_percent=100 * (value / item['reference_length'] - 1))
        elif mode == 'fragment':
            branches = [dict(bank_id=row['bank_id'], **intervene(row, program['expression'], 'fragment', cfg))
                        for row in states]
            result.update(status='ok', branches=branches,
                          gap_percent=float(np.mean([100 * (r['best_length'] / item['reference_length'] - 1)
                                                     for r in branches])))
        else:
            raise ValueError(mode)
    except Exception as exc:
        result.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
    result.update(worker_cpu_seconds=time.process_time() - cpu,
                  service_wall_seconds=time.perf_counter() - start)
    return result


def ensure_measurements(output, role, mode, items, programs, seeds, cfg, workers, deadline):
    """Resume individual immutable measurements; a failed measurement is not retried."""
    paths, pending = [], []
    for item in items:
        states = None
        if mode == 'fragment':
            bank = read(cache_path(output, role, 'bank', item['instance_id']))
            if bank['status'] != 'ok':
                raise RuntimeError('Failed fixed state-bank construction: ' + item['instance_id'])
            states = bank['states']
        for program in ([None] if mode == 'bank' else programs):
            for seed in ([None] if mode in ('bank', 'fragment') else seeds):
                path = cache_path(output, role, mode, item['instance_id'],
                                  program['program_sha256'] if program else None, seed)
                paths.append(path)
                if not path.exists():
                    pending.append((path, (mode, item, program, seed, cfg, states)))
    if pending:
        if time.monotonic() >= deadline:
            raise TimeoutError('Configured host runtime cap reached before measurement batch')
        print(f'{role}/{mode}: {len(pending)} new, {len(paths)-len(pending)} retained', flush=True)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(measure, job): path for path, job in pending}
            for count, future in enumerate(as_completed(futures), 1):
                path = futures[future]
                write(path, future.result())
                if count % 256 == 0:
                    print(f'{role}/{mode}: {count}/{len(pending)} saved', flush=True)
        # Do not cancel in-flight work: every submitted finite-work task is
        # collected and persisted before reporting a host-cap overrun. An OS
        # process termination remains an interrupted run, never a completed
        # cost record. This cap is a batch-boundary guard, not a hard timeout.
        if time.monotonic() >= deadline:
            raise TimeoutError('Configured host runtime cap reached at batch boundary; all submitted results retained')
    return [read(path) for path in paths]


def load_screening(output, items, programs, seed):
    rows = {}
    for item in items:
        iid = item['instance_id']
        rows[('bank', iid, None)] = read(cache_path(output, 'screening', 'bank', iid))
        for p in programs:
            sha = p['program_sha256']
            for mode in ('endpoint', 'fragment'):
                rows[(mode, iid, sha)] = read(cache_path(output, 'screening', mode, iid, sha,
                                                       seed if mode == 'endpoint' else None))
    return rows


def rank_programs(program_order, instance_ids, mode, records):
    """Failed rules rank last; fixed randomized candidate order breaks exact ties."""
    ranked = []
    for index, sha in enumerate(program_order):
        observed = [records[(mode, iid, sha)] for iid in instance_ids]
        ok = bool(observed) and all(x['status'] == 'ok' for x in observed)
        mean = float(np.mean([r['gap_percent'] for r in observed])) if ok else None
        ranked.append(dict(program_sha256=sha, mean_gap_percent=mean, valid=ok, tie_order=index))
    return sorted(ranked, key=lambda r: (not r['valid'], r['mean_gap_percent'] if r['valid'] else 0,
                                         r['tie_order']))


def replay_arm(arm, budget, pairs, program_order, records, cfg):
    """Charge complete size-balanced blocks; never peek at unaffordable outcomes."""
    spent, ledger = 0.0, []
    overhead_start = time.process_time()

    def consume(mode, candidates, ceiling):
        nonlocal spent
        accepted = []
        for pair in pairs:
            tasks = []
            if mode == 'fragment':
                tasks.extend(records[('bank', iid, None)] for iid in pair)
            tasks.extend(records[(mode, iid, sha)] for iid in pair for sha in candidates)
            cost = sum(r['worker_cpu_seconds'] for r in tasks)
            if spent + cost > ceiling + 1e-12:
                break
            ledger.append(dict(mode=mode, instance_ids=pair, programs=candidates,
                               bank_cpu_seconds=sum(r['worker_cpu_seconds'] for r in tasks if r['mode'] == 'bank'),
                               task_cpu_seconds=cost, cumulative_cpu_seconds=spent + cost))
            spent += cost
            accepted.extend(pair)
        return accepted

    fragment_ids, shortlist = [], list(program_order)
    if arm == 'F':
        fragment_ids = consume('fragment', program_order, budget * cfg['fragment_budget_fraction'])
        fragment_ranking = rank_programs(program_order, fragment_ids, 'fragment', records)
        shortlist = [r['program_sha256'] for r in fragment_ranking if r['valid']][:cfg['fragment_top_k']]
        if not shortlist:
            # Lack of an affordable fragment block cannot grant free endpoint access.
            return dict(status='insufficient_budget', selected_program_sha256=None,
                        spent_cpu_seconds=spent, unspent_cpu_seconds=budget-spent, ledger=ledger,
                        fragment_instances=fragment_ids, endpoint_instances=[], shortlist=[],
                        selection_cpu_seconds=time.process_time()-overhead_start)
    endpoint_ids = consume('endpoint', shortlist, budget)
    ranking = rank_programs(shortlist, endpoint_ids, 'endpoint', records)
    valid = [r for r in ranking if r['valid']]
    return dict(status='selected' if valid else 'insufficient_budget',
                selected_program_sha256=valid[0]['program_sha256'] if valid else None,
                spent_cpu_seconds=spent, unspent_cpu_seconds=budget-spent,
                ledger=ledger, fragment_instances=fragment_ids, endpoint_instances=endpoint_ids,
                shortlist=shortlist, endpoint_ranking=ranking,
                selection_cpu_seconds=time.process_time()-overhead_start)


def _run_study_locked(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    cfg = read(args.config)
    if args.workers < 1:
        raise ValueError('workers must be positive')
    deadline = time.monotonic() + float(cfg.get('cpu_host_hours_cap', 12)) * 3600
    identity = dict(config_sha256=digest(args.config), pool_sha256=digest(args.pool),
                    screening_inputs_sha256=digest(args.prepare / 'screening_instances.json'),
                    source_sha256=source_hashes(), workers=args.workers)
    freeze_or_check(output / 'protocol_frozen.json',
                    dict(identity=identity, protocol=cfg, at_utc=stamp(), final_opened=False))
    if (output / 'completed.json').exists():
        complete = read(output / 'completed.json')
        if complete['selections_sha256'] != digest(output / 'selections_frozen.json'):
            raise ValueError('Completed selection freeze changed')
        if complete['evaluation_inputs_sha256'] != digest(args.prepare / 'evaluation_instances.json'):
            raise ValueError('Completed evaluation inputs changed')
        if complete['measurements_manifest_sha256'] != digest(output / 'measurements_manifest.json'):
            raise ValueError('Completed measurements manifest changed')
        for row in read(output / 'measurements_manifest.json')['files']:
            if digest(output / row['path']) != row['sha256']:
                raise ValueError('Completed measurement changed: ' + row['path'])
        print('Completed study identities and all measurement hashes verified; no rerun.', flush=True)
        return
    pool = read(args.pool)
    programs = []
    for p in pool['programs']:
        canonical = canonical_program(p['expression'])
        if canonical['program_sha256'] != p['program_sha256']:
            raise ValueError('Noncanonical frozen program')
        programs.append(canonical)
    if not programs or len({p['program_sha256'] for p in programs}) != len(programs):
        raise ValueError('Empty or duplicate frozen rule pool')
    screening_all = read(args.prepare / 'screening_instances.json')
    pilot = balanced_prefix(screening_all, cfg['pilot_instances_per_size'])
    full = balanced_prefix(screening_all, cfg['full_instances_per_size'])
    if len({coordinate_hash(r['coords']) for r in full}) != len(full):
        raise ValueError('Duplicated screening originals')
    seed = cfg['screening_solver_seed']
    ensure_measurements(output, 'screening', 'endpoint', pilot, programs, [seed], cfg, args.workers, deadline)
    ensure_measurements(output, 'screening', 'bank', pilot, programs, [], cfg, args.workers, deadline)
    ensure_measurements(output, 'screening', 'fragment', pilot, programs, [], cfg, args.workers, deadline)
    pilot_records = load_screening(output, pilot, programs, seed)
    endpoint_cpu = sum(r['worker_cpu_seconds'] for key, r in pilot_records.items() if key[0] == 'endpoint')
    pilot_all_cpu = sum(r['worker_cpu_seconds'] for r in pilot_records.values())
    full_ratio = len(full) / len(pilot)
    projected_cpu = full_ratio * (pilot_all_cpu + endpoint_cpu * len(cfg['evaluation_solver_seeds']))
    # Only measured runtime enters expansion. No pilot quality or held-out outcomes.
    projected_host_seconds = projected_cpu / args.workers * 2
    expand = projected_host_seconds <= float(cfg.get('cpu_host_hours_cap', 12)) * 3600
    active = full if expand else pilot
    budget_record = dict(identity=dict(protocol=identity, pilot_ids=[x['instance_id'] for x in pilot]),
                         at_utc=stamp(), base_cpu_seconds=endpoint_cpu,
                         budgets=[dict(multiplier=m, cpu_seconds=endpoint_cpu*m) for m in cfg['budget_multipliers']],
                         primary_multiplier=cfg.get('primary_budget_multiplier', max(cfg['budget_multipliers'])),
                         pilot_measured_cpu_seconds=pilot_all_cpu,
                         projected_full_measurement_cpu_seconds=projected_cpu,
                         projected_host_seconds_with_2x_margin=projected_host_seconds,
                         expansion_uses_runtime_only=True, expanded_to_full=expand,
                         screening_instances_per_size=cfg['full_instances_per_size'] if expand else cfg['pilot_instances_per_size'],
                         active_screening_ids=[x['instance_id'] for x in active],
                         evaluation_instances_per_size=cfg['full_instances_per_size'] if expand else cfg['pilot_instances_per_size'],
                         evaluation_inputs_opened=False)
    budget_record = freeze_or_check(output / 'budgets_frozen.json', budget_record)
    # Reuse the original runtime decision on resume, never newly observed host noise.
    active_ids = set(budget_record['active_screening_ids'])
    active = [x for x in full if x['instance_id'] in active_ids]
    for mode in ('endpoint', 'bank', 'fragment'):
        ensure_measurements(output, 'screening', mode, active, programs, [seed], cfg, args.workers, deadline)
    records = load_screening(output, active, programs, seed)
    selection_path = output / 'selections_frozen.json'
    if not selection_path.exists():
        selections = []
        for screening_seed in cfg['screening_seeds']:
            pairs = ordered_pairs(active, screening_seed)
            rng = np.random.default_rng(screening_seed + 1000000)
            order = [programs[int(i)]['program_sha256'] for i in rng.permutation(len(programs))]
            random_sha = order[0]
            for b in budget_record['budgets']:
                for arm in ('E', 'F'):
                    result = replay_arm(arm, b['cpu_seconds'], pairs, order, records, cfg)
                    selections.append(dict(arm=arm, screening_seed=screening_seed,
                                           budget_multiplier=b['multiplier'], budget_cpu_seconds=b['cpu_seconds'], **result))
                selections.append(dict(arm='random', screening_seed=screening_seed,
                                       budget_multiplier=b['multiplier'], budget_cpu_seconds=b['cpu_seconds'],
                                       status='selected', selected_program_sha256=random_sha,
                                       spent_cpu_seconds=0.0, unspent_cpu_seconds=b['cpu_seconds'], ledger=[]))
        write(selection_path, dict(at_utc=stamp(), protocol_sha256=digest(output/'protocol_frozen.json'),
                                   budgets_sha256=digest(output/'budgets_frozen.json'),
                                   pool_sha256=digest(args.pool), selections=selections,
                                   programs=programs, evaluation_inputs_opened=False, final_opened=False,
                                   cost_scope=__doc__))
    selections = read(selection_path)
    if selections['protocol_sha256'] != digest(output/'protocol_frozen.json') or selections['budgets_sha256'] != digest(output/'budgets_frozen.json'):
        raise ValueError('Selection freeze protocol mismatch')
    # This is deliberately the first read or hash of evaluation_instances.json.
    evaluation = balanced_prefix(read(args.prepare/'evaluation_instances.json'),
                                 budget_record['evaluation_instances_per_size'])
    screening_hashes = {coordinate_hash(x['coords']) for x in screening_all}
    if {x['instance_id'] for x in screening_all} & {x['instance_id'] for x in evaluation}:
        raise ValueError('Screening/evaluation instance-ID overlap')
    if any(coordinate_hash(x['coords']) in screening_hashes for x in evaluation):
        raise ValueError('Screening/evaluation coordinate overlap')
    if len({coordinate_hash(x['coords']) for x in evaluation}) != len(evaluation):
        raise ValueError('Duplicate evaluation originals')
    freeze_or_check(output/'evaluation_opened.json',
                    dict(identity=dict(evaluation_inputs_sha256=digest(args.prepare/'evaluation_instances.json'),
                                       selections_sha256=digest(selection_path)),
                         at_utc=stamp(), instance_ids=[x['instance_id'] for x in evaluation], final_opened=False))
    ensure_measurements(output, 'evaluation', 'endpoint', evaluation, programs,
                        cfg['evaluation_solver_seeds'], cfg, args.workers, deadline)
    paths = sorted((output/'measurements').rglob('*.json'))
    manifest = dict(files=[dict(path=p.relative_to(output).as_posix(), sha256=digest(p)) for p in paths])
    write(output/'measurements_manifest.json', manifest)
    measures = [read(p) for p in paths]
    write(output/'completed.json', dict(status='completed', at_utc=stamp(),
          protocol_sha256=digest(output/'protocol_frozen.json'), selections_sha256=digest(selection_path),
          evaluation_inputs_sha256=digest(args.prepare/'evaluation_instances.json'),
          measurements_manifest_sha256=digest(output/'measurements_manifest.json'),
          unique_measurement_tasks=len(measures), failed_measurement_tasks=sum(r['status']!='ok' for r in measures),
          full_measurement_worker_cpu_seconds=sum(r['worker_cpu_seconds'] for r in measures),
          current_invocation_wall_seconds=time.perf_counter()-started,
          current_invocation_parent_cpu_seconds=time.process_time()-cpu,
          evaluation_instances=len(evaluation), screening_instances=len(active), final_opened=False,
          interpretation='measured-cost offline replay; full measurement and per-arm charged cost are distinct'))
    print('Completed: ' + str(output/'completed.json'), flush=True)


def run_study(args):
    with output_lock(args.output):
        return _run_study_locked(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'prepare', 'pool', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    try:
        run_study(args)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        write(args.output/('failure-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')+'.json'),
              dict(at_utc=stamp(), error=repr(exc), traceback=traceback.format_exc(), final_opened=False))
        raise


if __name__ == '__main__':
    main()
