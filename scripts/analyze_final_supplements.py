"""Independently audit every frozen final supplement; never run a solver.

All five solver seeds and every frozen method are retained. Timing has two
quality observations per trajectory, but physical trajectory cost is counted
once. Missing deadline routes are never imputed or silently dropped. This
descriptive supplement does not replace the separately frozen F-minus-E test.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np

from prepare_final_inputs import (atomic_json, digest, read, require, safe_path,
                                  signature, stamp, verify_freeze)
from analyze_final import (audit_items, expected_methods, fallback_route,
                           finite_nonnegative, independent_cost)


SUPPLEMENT_ANALYSIS = dict(
    required_components=['references', 'neural_fixed_work', 'cpu_timing', 'neural_timing'],
    solver_seeds=[0, 1, 2, 3, 4], deadline_seconds=[1.0, 5.0],
    groupings=['all', 'source', 'group', 'nodes'],
    seed_aggregation='equal_five_within_original',
    missing_timing_policy='no_imputation_complete_original_mean_and_explicit_available_only_mean',
    comparisons='descriptive_all_frozen_methods_no_selection',
    cost_policy='separate_nonadditive_scopes_keep_unknown_interrupted_costs')
REFERENCE_METHODS = ['lkh1000', 'lehd_greedy', 'lehd_rrc10']
NEURAL_METHOD = dict(id='neural_direct', kind='neural_direct', aliases=[dict(alias='neural_direct')])


def close(actual, expected, label, tolerance=1e-9):
    require(type(actual) in (int, float) and math.isfinite(actual) and
            abs(actual - expected) <= tolerance * max(1., abs(expected)), label)


def protocol(primary, timing):
    """Check analysis commitments before reading coordinates or outcomes."""
    require(primary.get('supplement_analysis') == SUPPLEMENT_ANALYSIS,
            'Missing or changed predeclared supplement_analysis')
    seeds = SUPPLEMENT_ANALYSIS['solver_seeds']
    require(primary['reference_protocol']['methods'] == REFERENCE_METHODS and
            primary['reference_protocol']['solver_seeds'] == seeds and
            primary['neural_protocol']['solver_seeds'] == seeds == primary['protocol']['solver_seeds'],
            'Supplement method/seed protocol mismatch')
    require(primary['reference_protocol']['instances'] == primary['neural_protocol']['instances'] ==
            primary['protocol']['instances'] == 1194, 'Supplement requires all 1194 originals')
    require(primary['neural_protocol']['exact_work_sweeps'] == primary['protocol']['exact_work_sweeps'] == 200,
            'Neural exact-work protocol changed')
    require(timing['protocol']['solver_seeds'] == seeds and timing['protocol']['instances'] == 138 and
            timing['protocol']['deadline_seconds'] == SUPPLEMENT_ANALYSIS['deadline_seconds'],
            'Timing population, seeds or deadlines changed')


def ordered_chunks(items, cfg):
    ordered = [items[int(i)] for i in np.random.default_rng(cfg['schedule_seed']).permutation(len(items))]
    return [ordered[i:i + cfg['chunk_instances']] for i in range(0, len(ordered), cfg['chunk_instances'])]


def read_bound(study, relative, hashes):
    path = safe_path(study, relative)
    require(digest(path) == hashes[relative], 'Supplement artifact hash mismatch: ' + relative)
    return read(path)


def complete_header(study, identity):
    study = Path(study)
    complete, schedule = read(study / 'completed.json'), read(study / 'schedule_frozen.json')
    require(complete.get('status') == 'completed', 'Supplement is incomplete: ' + str(study))
    require(complete['identity'] == schedule['identity'] == identity, 'Supplement input identity mismatch')
    return study, complete, schedule


def check_inventory(study, directory, expected):
    actual = {p.relative_to(study).as_posix() for p in (study / directory).glob('*.json')
              if not p.name.endswith('.started.json')}
    require(actual == expected, 'Missing or extra completed supplement artifacts')


def scalar_costs(row, names, nullable=()):
    result = {}
    for name in names:
        value = row.get(name)
        if value is None:
            require(name in nullable, 'Missing measured cost: ' + name)
            result[name] = None
        else:
            result[name] = finite_nonnegative(value, name)
    return result


def route_metrics(row, item, seed, method, component, *, timed=False):
    require(row['instance_id'] == item['instance_id'] and row['seed'] == seed and row['method'] == method,
            'Supplement route identity/seed mismatch')
    for name in ('source', 'group', 'nodes', 'distance_convention', 'reference_length'):
        require(row[name] == item[name], 'Supplement route metadata changed: ' + name)
    require(type(row['solver_failed']) is bool, 'Missing supplement failure marker')
    require(not row['solver_failed'] or bool(row.get('error')), 'Unexplained supplement failure')
    available = row.get('status', 'available') == 'available'
    if not available:
        require(timed and row['status'] == 'unavailable' and row['fallback'] is None,
                'Only timing permits unavailable quality')
        require(all(row.get(name) is None for name in
                    ('best_tour', 'original_length', 'gap_percent', 'completed_seconds')),
                'Unavailable timing result has imputed quality')
        actual, gap = None, None
    else:
        actual = independent_cost(item['coords'], row['best_tour'], item['distance_convention'])
        gap = 100. * (actual / item['reference_length'] - 1.)
        close(row['original_length'], actual, 'Independent supplement route cost mismatch')
        close(row['gap_percent'], gap, 'Independent supplement gap mismatch')
        require(row.get('independently_repriced') is True, 'Missing pricing evidence')
        if timed:
            require(row['fallback'] is None, 'Timing must retain snapshots, not substitute NN')
        elif row['solver_failed']:
            require(row['fallback'] == 'nn' and row['best_tour'] == fallback_route(item, seed),
                    'Failed supplement route did not use frozen seeded NN')
        else:
            require(row['fallback'] is None and row.get('error') is None, 'Unmarked supplement fallback/error')
    return dict(component=component, instance_id=item['instance_id'], source=item['source'], group=item['group'],
                nodes=item['nodes'], seed=seed, method=method, distance_convention=item['distance_convention'],
                reference_length=item['reference_length'], available=available, original_length=actual,
                gap_percent=gap, solver_failed=row['solver_failed'], fallback=row['fallback'],
                deadline_seconds=row.get('deadline_seconds'))


def profile_costs(profile):
    """Keep measured callback subsets; they are not additional service cost."""
    return {name: finite_nonnegative(value, name) for name, value in profile.items()
            if name.endswith(('_seconds', '_milliseconds')) and value is not None}


def cost_evidence(study, complete, directory, extra_hashes=None):
    """Retain receipts and interrupted history without claiming full project cost."""
    evidence = {}
    for folder in ('attempts', directory):
        for path in sorted((study / folder).glob('*.json')):
            if folder == directory and not path.name.endswith('.started.json'):
                continue
            evidence[path.relative_to(study).as_posix()] = read(path)
    extra_hashes = extra_hashes or {}
    for relative in extra_hashes:
        evidence[relative] = read_bound(study, relative, extra_hashes)
    missing_histories = []
    for relative, row in evidence.items():
        prior = row.get('prior_interrupted_attempt', row.get('previous_interrupted_attempt'))
        while prior is not None:
            missing_histories.append(dict(receipt=relative, attempt=prior.get('attempt'),
                                          consumed_cpu_seconds=None, consumed_gpu_seconds=None))
            prior = prior.get('prior_interrupted_attempt', prior.get('previous_interrupted_attempt'))
    return dict(full_project_cost_included=False, fully_observable_total_cost=False,
                unknown_interrupted_attempts=missing_histories,
                incomplete_coordinator_receipts=[name for name, row in evidence.items()
                    if name.startswith('attempts/') and row.get('status') != 'completed'],
                artifact_sha256={name: digest(safe_path(study, name)) for name in evidence},
                receipt_records=evidence,
                scope='Service, chunk/task, model loading and coordinator clocks overlap; never add all wall clocks. '
                      'CPU/GPU work of interrupted attempts may be unobserved; absent values are not zero.')


def audit_fixed(study, items, cfg, identity, component):
    """Check fixed-work neural and own-budget external outputs independently."""
    require(component in ('references', 'neural_fixed_work'), 'Unknown fixed supplement')
    study, complete, schedule = complete_header(study, identity)
    methods = REFERENCE_METHODS if component == 'references' else ['neural_direct']
    chunks = ordered_chunks(items, cfg)
    require(schedule['config'] == cfg and schedule['concurrency'] == schedule['numeric_threads'] == 1,
            'Supplement fixed schedule/protocol mismatch')
    require(schedule['chunks'] == [[r['instance_id'] for r in chunk] for chunk in chunks],
            'Supplement fixed instance schedule mismatch')
    require((schedule['methods'] if component == 'references' else [schedule['method']]) == methods,
            'Supplement fixed method coverage mismatch')
    require(complete['original_instances'] == len(items) and complete['methods'] == methods and
            complete['solver_seeds'] == cfg['solver_seeds'], 'Supplement completion population mismatch')
    expected = {f'chunks/{index:05d}-{method}.json' for index in range(len(chunks)) for method in methods}
    require(set(complete['chunks_sha256']) == expected, 'Supplement completion chunk grid mismatch')
    check_inventory(study, 'chunks', expected)
    rows, chunks_cost = [], []
    for index, chunk in enumerate(chunks):
        item_by_id = {item['instance_id']: item for item in chunk}
        for method in methods:
            relative = f'chunks/{index:05d}-{method}.json'
            payload = read_bound(study, relative, complete['chunks_sha256'])
            request = dict(identity=identity, config=cfg, method=method, items=chunk)
            result = payload['result']
            require(payload['status'] == result['status'] == 'completed' and
                    payload['request_sha256'] == signature(request) and
                    payload['result_sha256'] == signature(result), 'Supplement request/result hash mismatch')
            expected_rows = {(item['instance_id'], seed) for item in chunk for seed in cfg['solver_seeds']}
            seen = set()
            for row in result['records']:
                key = row['instance_id'], row['seed']
                require(key in expected_rows and key not in seen, 'Missing/duplicate fixed supplement route')
                seen.add(key)
                item = item_by_id[key[0]]
                metric = route_metrics(row, item, key[1], method, component)
                require(row['reference_used_only_for_scoring'] is True, 'Missing scoring-only reference contract')
                if component == 'references':
                    if not row['solver_failed']:
                        details = row['solver_details']
                        if method == 'lkh1000':
                            require(details['max_trials'] == cfg['max_trials'] == 1000 and
                                    details['integer_input_scale'] ==
                                    (1 if item['distance_convention'] == 'tsplib_euc_2d' else 1000000),
                                    'External LKH budget/objective changed')
                        else:
                            require(details['rrc_budget'] == (0 if method == 'lehd_greedy' else 10) and
                                    details['model_input_reference_tour'] is False and
                                    details['tsplib_global_minmax_normalization'] ==
                                    (item['distance_convention'] == 'tsplib_euc_2d'),
                                    'External LEHD search/normalization changed')
                    metric['service_cost'] = scalar_costs(row,
                        ['service_wall_seconds', 'service_parent_cpu_seconds', 'waited_child_cpu_seconds'],
                        nullable=['waited_child_cpu_seconds'])
                else:
                    budget = cfg['exact_work_sweeps'] * item['nodes'] * (item['nodes'] - 3) // 2
                    require(row['requested_delta_evaluations'] == budget and
                            type(row['delta_evaluations']) is int and 0 <= row['delta_evaluations'] <= budget,
                            'Neural fixed work budget mismatch')
                    require(row['online_feature_and_inference_cost_included'] is True,
                            'Neural feature/inference cost excluded')
                    if not row['solver_failed']:
                        require(row['delta_evaluations'] == budget and
                                row['completed_sweeps'] == cfg['exact_work_sweeps'] and
                                row['neural_profile']['calls'] == row['penalty_events'],
                                'Successful neural route missed frozen work')
                    metric['delta_evaluations'] = row['delta_evaluations']
                    metric['callback_subset_cost'] = profile_costs(row['neural_profile'])
                    metric['service_cost'] = scalar_costs(row, ['service_wall_seconds', 'service_host_cpu_seconds'])
                rows.append(metric)
            require(seen == expected_rows, 'Fixed supplement seed grid incomplete')
            chunks_cost.append(dict(artifact=relative, **scalar_costs(result, ['wall_seconds'])))
    require(complete['records'] == len(rows) and complete['failures'] == sum(r['solver_failed'] for r in rows),
            'Fixed supplement completion counters mismatch')
    loads = complete.get('model_loads_sha256')
    require(isinstance(loads, dict) and set(loads) == set(complete['model_load_records']),
            'Model-load cost records require completion-bound hashes')
    require(set(loads) == {p.relative_to(study).as_posix() for p in (study / 'model_loads').glob('*.json')},
            'Missing/extra model-load evidence')
    costs = cost_evidence(study, complete, 'chunks', loads)
    load_measurements = []
    for relative in loads:
        row = costs['receipt_records'][relative]
        cpu_field = 'parent_cpu_seconds' if component == 'references' else 'host_cpu_seconds'
        require(row['status'] in ('completed', 'failed'), 'Unknown model-load receipt status')
        load_measurements.append(dict(artifact=relative, status=row['status'],
                                     **scalar_costs(row, ['wall_seconds', cpu_field])))
    costs.update(chunk_wall_measurements=chunks_cost, route_service_measurements_count=len(rows),
                 loading_is_separate_from_route_service=True, model_load_measurements=load_measurements,
                 known_chunk_wall_seconds=math.fsum(r['wall_seconds'] for r in chunks_cost),
                 route_service_totals={name: measured_sum([r['service_cost'] for r in rows], name)
                    for name in sorted({k for row in rows for k in row['service_cost']})})
    return rows, costs, dict(component=component, status='passed', original_instances=len(items),
        records=len(rows), failed_records=sum(r['solver_failed'] for r in rows),
        completion_sha256=digest(study / 'completed.json'), schedule_sha256=digest(study / 'schedule_frozen.json'),
        artifacts_sha256=complete['chunks_sha256'])


def audit_trajectory(trajectory, item, seed, method, cfg, component, hard_failure=False):
    hard = bool(hard_failure or trajectory.get('hard_worker_failure', False))
    require(trajectory.get('nested_trajectory') is True and trajectory.get('late_updates_excluded') is True,
            'Timing does not guarantee conservative nested snapshots')
    require(type(trajectory['solver_failed']) is bool, 'Missing trajectory failure status')
    actual_rows = trajectory['records']
    require([r['deadline_seconds'] for r in actual_rows] == cfg['deadline_seconds'],
            'Timing deadline grid incomplete')
    cost = scalar_costs(trajectory, ['search_wall_seconds', 'search_cpu_seconds', 'audit_wall_seconds'],
                        nullable=['search_wall_seconds', 'search_cpu_seconds', 'audit_wall_seconds'] if hard else [])
    crossings = trajectory.get('crossings', [])
    for crossing in crossings:
        require(crossing['deadline_seconds'] in cfg['deadline_seconds'] and crossing['late_update_excluded'] is True,
                'Unknown or included late timing atom')
        began = finite_nonnegative(crossing['started_seconds'], 'atomic start')
        ended = finite_nonnegative(crossing['completed_seconds'], 'atomic completion')
        require(began < crossing['deadline_seconds'] <= ended, 'Invalid timing atom crossing')
        close(crossing['atomic_overrun_seconds'], ended - crossing['deadline_seconds'], 'Atomic overrun mismatch')
    rows, previous = [], None
    for row in actual_rows:
        require(row['aliases'] == method['aliases'] and row['kind'] == method['kind'] and
                row.get('program_sha256') == method.get('program_sha256'), 'Timing method alias/program mismatch')
        require(row['solver_failed'] == trajectory['solver_failed'], 'Timing row/trajectory failure mismatch')
        metric = route_metrics(row, item, seed, method['id'], component, timed=True)
        if hard:
            require(row['solver_failed'] and not metric['available'], 'Hard worker failure must be explicit unavailable')
        if metric['available']:
            completed = finite_nonnegative(row['completed_seconds'], 'snapshot completion')
            require(completed <= row['deadline_seconds'], 'Late timing result backdated into deadline')
            if cost['search_wall_seconds'] is not None:
                require(completed <= cost['search_wall_seconds'] + 1e-9, 'Snapshot is later than measured search')
            require(type(row['sweeps']) is int and row['sweeps'] >= 0 and
                    row['delta_evaluations'] == row['sweeps'] * item['nodes'] * (item['nodes'] - 3) // 2,
                    'Timing snapshot is not a completed full sweep')
            if previous is not None:
                require(row['original_length'] <= previous['original_length'] + 1e-9 and
                        completed >= previous['completed_seconds'], 'Non-nested timing snapshots')
            previous = row
            metric['completed_seconds'] = completed
            metric['delta_evaluations'] = row['delta_evaluations']
        else:
            require(previous is None, 'Later deadline lost an available snapshot')
            metric['completed_seconds'] = None
            metric['delta_evaluations'] = None
        expected_overrun = max([c['atomic_overrun_seconds'] for c in crossings
                                if c['deadline_seconds'] == row['deadline_seconds']] or [0.])
        if row.get('atomic_overrun_seconds') is None:
            require(hard, 'Missing atomic-overrun measurement')
            metric['atomic_overrun_seconds'] = None
        else:
            close(row['atomic_overrun_seconds'], expected_overrun, 'Timing per-deadline overrun mismatch')
            metric['atomic_overrun_seconds'] = float(row['atomic_overrun_seconds'])
        metric['hard_worker_failure'] = hard
        rows.append(metric)
    if component == 'neural_timing' and not hard:
        require(trajectory.get('online_profile_includes_late_atomic_work') is True,
                'Neural timing profile omitted late work')
        cost['callback_subset_cost'] = profile_costs(trajectory['neural_online_profile'])
    for metric in rows:
        metric['shared_trajectory_cost'] = {name: cost[name] for name in
            ('search_wall_seconds', 'search_cpu_seconds', 'audit_wall_seconds')}
    return rows, dict(instance_id=item['instance_id'], seed=seed, method=method['id'],
                     hard_worker_failure=hard, **cost)


def audit_timing(study, items, primary, supplement, identity, component):
    require(component in ('cpu_timing', 'neural_timing'), 'Unknown timed supplement')
    study, complete, schedule = complete_header(study, identity)
    cfg = supplement['protocol']
    methods = expected_methods(primary) if component == 'cpu_timing' else [NEURAL_METHOD]
    ordered = [items[int(i)] for i in np.random.default_rng(cfg['schedule_seed']).permutation(len(items))]
    require(schedule['protocol'] == cfg and schedule['workers'] == schedule['threads'] == 1 and
            schedule['instance_order'] == [r['instance_id'] for r in ordered], 'Timing schedule changed')
    require((schedule['methods'] if component == 'cpu_timing' else [schedule['method']]) == methods,
            'Timing frozen method grid changed')
    if component == 'neural_timing':
        require(schedule['neural_timing'] == supplement['neural_timing'] and
                schedule['neural_protocol'] == primary['neural_protocol'] and
                schedule['neural_assets'] == primary['neural_assets'], 'Neural timing model/service changed')
    require(complete['original_instances'] == len(items) and complete['solver_seeds'] == cfg['solver_seeds'],
            'Timing completion population mismatch')
    deadlines_key = 'deadlines_seconds' if component == 'cpu_timing' else 'deadline_seconds'
    require(complete[deadlines_key] == cfg['deadline_seconds'], 'Timing completion deadlines mismatch')
    expected = {f'tasks/{index:04d}-{method["id"]}.json' for index in range(len(items)) for method in methods}
    require(set(complete['tasks_sha256']) == expected, 'Timing completion task grid mismatch')
    check_inventory(study, 'tasks', expected)
    rows, trajectory_cost, task_cost = [], [], []
    for index, item in enumerate(ordered):
        for method in methods:
            relative = f'tasks/{index:04d}-{method["id"]}.json'
            payload = read_bound(study, relative, complete['tasks_sha256'])
            result = payload['result']
            request = dict(config=cfg, item=item, method=method)
            require(payload['status'] == result['status'] == 'completed' and
                    payload['request_sha256'] == signature(request) and
                    payload['result_sha256'] == signature(result), 'Timing request/result hash mismatch')
            hard = result.get('hard_worker_failure', False)
            require(type(hard) is bool, 'Invalid hard-worker-failure marker')
            if hard:
                receipt = result.get('worker_receipt', {})
                require(result.get('hard_worker_failure_policy') ==
                        cfg.get('hard_worker_failure_policy') == 'record_all_seed_deadlines_unavailable_no_retry' and
                        bool(receipt.get('error')) and result.get('consumed_cpu_seconds') is None and
                        receipt.get('request_sha256') == signature(request), 'Hard timing failure lacks frozen receipt')
                close(result['subprocess_wall_seconds'], receipt['observed_wall_seconds'],
                      'Hard timing failure wall-clock receipt mismatch')
            else:
                require(result['cpu_affinity'] == [cfg['cpu_index']], 'Timing CPU affinity changed')
            require(len(result['trajectories']) == len(cfg['solver_seeds']), 'Timing solver-seed coverage mismatch')
            for seed, trajectory in zip(cfg['solver_seeds'], result['trajectories']):
                metrics, cost = audit_trajectory(trajectory, item, seed, method, cfg, component, hard)
                rows.extend(metrics)
                trajectory_cost.append(cost)
            task_cost.append(dict(artifact=relative, hard_worker_failure=hard,
                hard_failure_receipt=result.get('worker_receipt') if hard else None,
                **scalar_costs(result, ['subprocess_wall_seconds', 'worker_wall_seconds'],
                               nullable=['subprocess_wall_seconds', 'worker_wall_seconds'])))
    require(complete['records'] == len(rows) and complete['failed_records'] == sum(r['solver_failed'] for r in rows) and
            complete['unavailable_deadline_records'] == sum(not r['available'] for r in rows),
            'Timing completion counters mismatch')
    observed = [r['atomic_overrun_seconds'] for r in rows if r['atomic_overrun_seconds'] is not None]
    if observed:
        close(complete['max_atomic_overrun_seconds'], max(observed), 'Timing completion overrun mismatch')
    else:
        require(complete['max_atomic_overrun_seconds'] is None, 'Unknown overrun cannot be silently zero')
    if component == 'cpu_timing':
        require(complete['hard_worker_failed_tasks'] == sum(r['hard_worker_failure'] for r in task_cost) and
                complete['unknown_atomic_overrun_records'] == sum(r['atomic_overrun_seconds'] is None for r in rows),
                'Timing hard-failure/unknown-overrun counters changed')
    services = complete.get('services_sha256', {})
    if component == 'neural_timing':
        require(set(services) == {p.relative_to(study).as_posix() for p in (study / 'services').glob('*.json')},
                'Neural timing service cost evidence changed')
    costs = cost_evidence(study, complete, 'tasks', services)
    costs.update(trajectory_measurements=trajectory_cost, task_measurements=task_cost,
        trajectory_cost_counted_once_for_both_deadlines=True,
        unknown_hard_worker_costs=sum(r['hard_worker_failure'] for r in task_cost),
        trajectory_cost_totals={name: measured_sum(trajectory_cost, name) for name in
            ('search_wall_seconds', 'search_cpu_seconds', 'audit_wall_seconds')},
        task_cost_totals={name: measured_sum(task_cost, name) for name in
            ('subprocess_wall_seconds', 'worker_wall_seconds')},
        gpu_assistance_is_additional_resource=component == 'neural_timing')
    return rows, costs, dict(component=component, status='passed', original_instances=len(items), records=len(rows),
        failed_records=sum(r['solver_failed'] for r in rows), unavailable_records=sum(not r['available'] for r in rows),
        completion_sha256=digest(study / 'completed.json'), schedule_sha256=digest(study / 'schedule_frozen.json'),
        artifacts_sha256=complete['tasks_sha256'])


def measured_sum(rows, field):
    values = [r.get(field) for r in rows]
    return dict(known_sum=math.fsum(v for v in values if v is not None),
                observed_count=sum(v is not None for v in values), missing_count=sum(v is None for v in values))


def summaries(records, seeds):
    """Average within original first; incomplete originals stay visibly missing."""
    cells = defaultdict(list)
    for row in records:
        for scope in ('all', 'source:' + row['source'], 'group:' + row['group'], 'nodes:' + str(row['nodes'])):
            cells[(row['component'], row['method'], row['deadline_seconds'], scope)].append(row)
    output, instance_means = [], []
    for (component, method, deadline, scope), rows in sorted(cells.items(), key=lambda x: str(x[0])):
        originals = defaultdict(list)
        for row in rows:
            originals[row['instance_id']].append(row)
        complete_means, conditional_means = [], []
        for instance_id, group in sorted(originals.items()):
            require(sorted(r['seed'] for r in group) == seeds, 'Summary lost or duplicated a frozen solver seed')
            available = [r['gap_percent'] for r in group if r['available']]
            conditional = math.fsum(available) / len(available) if available else None
            full = conditional if len(available) == len(seeds) else None
            if full is not None:
                complete_means.append(full)
            if conditional is not None:
                conditional_means.append(conditional)
            if scope == 'all':
                instance_means.append(dict(component=component, method=method, deadline_seconds=deadline,
                    instance_id=instance_id, solver_seeds=seeds,
                    gap_percent_by_seed=[next(r['gap_percent'] for r in group if r['seed'] == seed) for seed in seeds],
                    failed_solver_seeds=sum(r['solver_failed'] for r in group), available_solver_seeds=len(available),
                    mean_gap_percent_all_five=full, mean_gap_percent_available_only=conditional))
        overrun = [r.get('atomic_overrun_seconds') for r in rows]
        observed_overrun = [x for x in overrun if x is not None]
        row = dict(component=component, method=method, deadline_seconds=deadline, scope=scope,
            original_instances=len(originals), records=len(rows), available_records=sum(r['available'] for r in rows),
            unavailable_records=sum(not r['available'] for r in rows),
            failed_records=sum(r['solver_failed'] for r in rows), failure_rate=sum(r['solver_failed'] for r in rows) / len(rows),
            complete_five_seed_originals=len(complete_means),
            incomplete_originals=len(originals) - len(complete_means),
            originals_with_any_available_seed=len(conditional_means),
            mean_gap_percent_complete_originals=math.fsum(complete_means) / len(complete_means) if complete_means else None,
            mean_gap_percent_available_only=math.fsum(conditional_means) / len(conditional_means) if conditional_means else None,
            missing_quality_imputed=False)
        if deadline is not None:
            row.update(overrun_records=sum(x > 0 for x in observed_overrun),
                       max_observed_atomic_overrun_seconds=max(observed_overrun) if observed_overrun else None,
                       unknown_atomic_overrun_records=len(rows) - len(observed_overrun))
            shared = [r['shared_trajectory_cost'] for r in rows]
            row['shared_full_trajectory_cost'] = {name: measured_sum(shared, name) for name in
                ('search_wall_seconds', 'search_cpu_seconds', 'audit_wall_seconds')}
            row['cost_is_shared_between_deadline_views_do_not_add'] = True
        else:
            service = [r['service_cost'] for r in rows]
            row['service_cost'] = {name: measured_sum(service, name) for name in sorted({k for r in service for k in r})}
        output.append(row)
    return output, instance_means


def analyze(prepared, freeze_path, timing_path, references, neural_fixed_work, cpu_timing, neural_timing, output):
    begin = time.perf_counter()
    primary, supplement = read(freeze_path), read(timing_path)
    verify_freeze(primary)
    protocol(primary, supplement)
    source = 'scripts/analyze_final_supplements.py'
    require(primary['files_sha256'].get(source) == digest(Path(__file__)), 'Supplement analysis source was not frozen')
    require({'scripts/analyze_final.py', 'scripts/evaluate_final_references.py', 'scripts/reference_solvers.py',
             'scripts/evaluate_final_neural.py', 'scripts/evaluate_final_timing.py',
             'scripts/evaluate_final_neural_timing.py'} <= set(primary['files_sha256']),
            'Supplement analysis/execution dependency omitted from freeze')
    require(supplement['status'] == 'frozen' and supplement['primary_freeze_sha256'] == digest(freeze_path) and
            supplement['manifest_sha256'] == primary['manifest_sha256'] and
            supplement['final_reference_costs_or_solver_results_read_before_freeze'] is False and
            supplement['method_changes_after_final_prohibited'] is True, 'Invalid timing freeze')
    from prepare_final_inputs import CODE
    for name, expected in supplement['files_sha256'].items():
        require(digest(safe_path(CODE, name)) == expected, 'Timing source dependency changed: ' + name)
    prepared = Path(prepared)
    proof, data = read(prepared / 'completed.json'), prepared / 'instances.jsonl'
    frozen_hash, timing_hash, data_hash = digest(freeze_path), digest(timing_path), digest(data)
    require(proof['status'] == 'completed' and proof['freeze_sha256'] == frozen_hash and
            proof['data_sha256'] == data_hash and proof['manifest_sha256'] == primary['manifest_sha256'] and
            proof['source_checks'] == primary['source_assets_sha256'], 'Prepared supplement inputs changed')
    items = [json.loads(line) for line in data.read_text(encoding='utf-8').splitlines()]
    require(len(items) == proof['original_instances'] == primary['protocol']['instances'], 'Wrong supplement population')
    audit_items(items)
    identities = supplement['timing_selection']['identities']
    wanted = {r['instance_id']: r for r in identities}
    selected = [item for item in items if item['instance_id'] in wanted]
    require(len(selected) == len(wanted) == len(identities) == supplement['protocol']['instances'],
            'Timing identity population missing or duplicated')
    for item in selected:
        require(all(item[k] == wanted[item['instance_id']][k] for k in ('source', 'nodes')), 'Timing identity metadata mismatch')
    base_identity = dict(freeze_sha256=frozen_hash, prepared_data_sha256=data_hash)
    timed_identity = dict(primary_freeze_sha256=frozen_hash, timing_freeze_sha256=timing_hash,
                          prepared_data_sha256=data_hash, manifest_sha256=primary['manifest_sha256'])
    outputs = [
        audit_fixed(references, items, primary['reference_protocol'],
                    dict(base_identity, reference_assets_sha256=signature(primary['reference_assets'])), 'references'),
        audit_fixed(neural_fixed_work, items, primary['neural_protocol'],
                    dict(base_identity, neural_assets_sha256=signature(primary['neural_assets'])), 'neural_fixed_work'),
        audit_timing(cpu_timing, selected, primary, supplement, timed_identity, 'cpu_timing'),
        audit_timing(neural_timing, selected, primary, supplement, timed_identity, 'neural_timing')]
    records = [row for rows, _, _ in outputs for row in rows]
    tables, means = summaries(records, SUPPLEMENT_ANALYSIS['solver_seeds'])
    summary = dict(status='passed', scope='all_four_declared_supplements_only', primary_F_minus_E_test_included=False,
        at_utc=stamp(), identity=dict(base_identity, timing_freeze_sha256=timing_hash), protocol=SUPPLEMENT_ANALYSIS,
        no_selection_from_final=True, physical_methods=expected_methods(primary) + [NEURAL_METHOD],
        all_frozen_aliases_retained=primary['aliases'], audit=[audit for _, _, audit in outputs],
        costs={audit['component']: costs for _, costs, audit in outputs}, tables=tables,
        interpretation=['External methods use their own budgets; LEHD retains author continuous-distance RRC even on TSPLIB.',
            'TSPLIB route quality is independently EUC_2D rounded; LKH and own GLS search that integer objective.',
            'Timing complete-original means exclude originals with any unavailable seed and state this denominator.',
            'Available-only means are conditional descriptive quantities, never replacements for missing outcomes.',
            'CPU and CUDA-assisted timing use different resources; no equal-compute claim is made.',
            'Model loading, callback subsets, route service, task/chunk and coordinator cost scopes must not be added blindly.'],
        analysis_source_sha256=digest(Path(__file__)), analysis_wall_seconds=time.perf_counter() - begin)
    require(digest(freeze_path) == frozen_hash and digest(timing_path) == timing_hash and digest(data) == data_hash,
            'Supplement inputs changed during analysis')
    verify_freeze(primary)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'instance_means.json', means)
    temp = out / 'route_metrics.jsonl.tmp'
    with temp.open('w', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    temp.replace(out / 'route_metrics.jsonl')
    atomic_json(out / 'verification.json', dict(status='passed', scope=summary['scope'], identity=summary['identity'],
        audited_components=SUPPLEMENT_ANALYSIS['required_components'], no_methods_selected_from_final=True,
        primary_analysis_also_required=True,
        output_sha256={name: digest(out / name) for name in ('summary.json', 'instance_means.json', 'route_metrics.jsonl')}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'freeze', 'timing-freeze', 'references', 'neural-fixed-work', 'cpu-timing', 'neural-timing', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.prepared, args.freeze, args.timing_freeze, args.references, args.neural_fixed_work,
                     args.cpu_timing, args.neural_timing, args.output)
    print(json.dumps(dict(status=result['status'], scope=result['scope'], components=len(result['audit']))))


if __name__ == '__main__':
    main()
