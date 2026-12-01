"""Audit frozen final routes and compare all four paired screening repetitions.

Five solver seeds are averaged within each original instance before inference.
The primary interval resamples original instances within fixed source/size
groups, conditional on all four frozen screening selections. A separately
labelled crossed interval also resamples the four screening repetitions. No
method, repetition, source group or budget is selected using final outcomes.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from prepare_final_inputs import (CODE, atomic_json, digest, normalized_programs,
    read, require, safe_path, signature, stamp, verify_freeze)
from tsp.data import coordinate_hash


def analysis_protocol(freeze):
    """Reject ambiguous comparisons before reading any result or coordinates."""
    cfg = freeze['protocol'].get('analysis', {})
    seeds = cfg.get('screening_seeds')
    require(isinstance(seeds, list) and len(seeds) == len(set(seeds)) == 4 and
            all(type(seed) is int for seed in seeds), 'Analysis needs four fixed screening seeds')
    require(cfg.get('primary_left_arm') == 'F' and cfg.get('primary_right_arm') == 'E',
            'Primary comparison must be frozen fragment F minus endpoint E')
    require(type(cfg.get('primary_budget_multiplier')) in (float, int) and
            np.isfinite(cfg['primary_budget_multiplier']) and cfg['primary_budget_multiplier'] > 0,
            'Missing positive primary budget multiplier')
    require(type(cfg.get('bootstrap_draws')) is int and cfg['bootstrap_draws'] >= 100,
            'At least 100 predeclared bootstrap draws are required')
    require(type(cfg.get('bootstrap_seed')) is int, 'Bootstrap seed must be frozen')
    for name, expected in [('confidence_level', .95), ('primary_resampling', 'original_instances'),
            ('stratification', 'source_group'), ('group_weighting', 'original_instance_count')]:
        require(cfg.get(name) == expected, 'Unsupported or missing analysis field: ' + name)
    require(type(cfg.get('report_crossed_interval')) is bool, 'Crossed-interval policy must be frozen')
    mapping = {}
    for alias in freeze['aliases']:
        if alias.get('arm') not in ('F', 'E') or alias.get('budget_multiplier') != cfg['primary_budget_multiplier']:
            continue
        key = (alias['arm'], alias.get('screening_seed'))
        require(key[1] in seeds and key not in mapping, 'Ambiguous or unpaired primary alias')
        mapping[key] = alias
    require(set(mapping) == {(arm, seed) for arm in ('F', 'E') for seed in seeds},
            'Each arm needs exactly one frozen alias for each of four screening repetitions')
    return cfg, mapping


def expected_methods(freeze):
    """Build the evaluator schema directly from frozen programs and aliases."""
    programs, aliases = normalized_programs(freeze)
    methods = [dict(id='program-' + sha, kind='program', expression=p['expression'], program_sha256=sha,
                    aliases=[a for a in aliases if a['program_sha256'] == sha])
               for sha, p in sorted(programs.items())]
    methods.extend(dict(id=name, kind=name, aliases=[dict(alias=name)])
                   for name in freeze['protocol']['traditional_baselines'])
    return methods


def independent_cost(coords, tour, convention):
    """Scalar coordinate repricing, independent of stored matrices and costs."""
    n = len(coords)
    require(isinstance(tour, list) and len(tour) == n and
            all(type(city) is int for city in tour) and sorted(tour) == list(range(n)), 'Invalid final tour')
    require(convention in ('continuous_euclidean', 'tsplib_euc_2d'), 'Unknown final distance convention')
    edges = []
    for a, b in zip(tour, tour[1:] + tour[:1]):
        dx = float(coords[a][0]) - float(coords[b][0])
        dy = float(coords[a][1]) - float(coords[b][1])
        value = math.sqrt(dx * dx + dy * dy)
        edges.append(math.floor(value + .5) if convention == 'tsplib_euc_2d' else value)
    return math.fsum(edges)


def fallback_route(item, seed):
    """Independently reconstruct the explicitly declared NN fallback."""
    coords = np.asarray(item['coords'], dtype=float)
    matrix = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2))
    if item['distance_convention'] == 'tsplib_euc_2d':
        matrix = np.floor(matrix + .5)
    route = [int(np.random.default_rng(seed).integers(len(coords)))]
    available = set(range(len(coords))) - set(route)
    while available:
        city = min(available, key=lambda j: (matrix[route[-1], j], j))
        route.append(city)
        available.remove(city)
    return route


def audit_items(items):
    """Check prepared identities and reprice supplied reference tours where present."""
    require(items and len({r['instance_id'] for r in items}) == len(items), 'Empty or duplicate prepared originals')
    for item in items:
        xy = np.asarray(item['coords'], dtype=float)
        require(xy.shape == (int(item['nodes']), 2) and np.isfinite(xy).all(), 'Malformed prepared coordinates')
        for field, quantized in [('coordinate_set_sha256', False), ('coordinate_float32_sha256', True)]:
            require(coordinate_hash(xy, quantized) == item[field], 'Prepared coordinate fingerprint mismatch')
        reference = float(item['reference_length'])
        require(np.isfinite(reference) and reference > 0, 'Invalid prepared reference')
        if item.get('reference_tour') is not None:
            cost = independent_cost(item['coords'], item['reference_tour'], item['distance_convention'])
            require(abs(cost - reference) <= 1e-9 * max(1., cost), 'Prepared reference tour cost mismatch')


def expected_schedule(items, freeze):
    cfg = freeze['protocol']
    ordering = np.random.default_rng(cfg['schedule_seed']).permutation(len(items))
    ordered = [items[int(i)] for i in ordering]
    return [ordered[i:i + cfg['chunk_instances']] for i in range(0, len(ordered), cfg['chunk_instances'])]


def finite_nonnegative(value, label):
    require(type(value) in (int, float) and np.isfinite(value) and value >= 0, 'Invalid recorded cost: ' + label)
    return float(value)


def audit_evaluation(study, items, freeze, identity):
    """Check the complete chunk grid, request hashes, alias coverage and routes."""
    study = Path(study)
    complete = read(study / 'completed.json')
    schedule = read(study / 'schedule_frozen.json')
    require(complete.get('status') == 'completed', 'Final evaluation is incomplete')
    cfg = freeze['protocol']
    methods = expected_methods(freeze)
    chunks = expected_schedule(items, freeze)
    require(schedule['identity'] == complete['identity'] == identity, 'Evaluation input identity mismatch')
    require(schedule['config'] == cfg and schedule['methods'] == methods, 'Evaluation method/protocol changed')
    require(schedule['chunks'] == [[r['instance_id'] for r in chunk] for chunk in chunks], 'Evaluation schedule changed')
    require(1 <= schedule['workers'] <= cfg.get('max_workers', 1) and schedule['threads'] == 1, 'Unfrozen parallelism')
    require(complete['aliases'] == freeze['aliases'] and complete['solver_seeds'] == cfg['solver_seeds'], 'Completed aliases/seeds changed')
    expected_paths = {f'chunks/{index:05d}-{method["id"]}.json' for index in range(len(chunks)) for method in methods}
    require(set(complete['chunks_sha256']) == expected_paths, 'Final chunk grid is missing or has extra methods')
    # Ignore start receipts; only the immutable completion manifest names results.
    records, chunk_costs, evidence, prior_attempts = {}, [], {}, []
    max_cost_error = 0.0
    for index, chunk in enumerate(chunks):
        originals = {item['instance_id']: item for item in chunk}
        for method in methods:
            relative = f'chunks/{index:05d}-{method["id"]}.json'
            path = safe_path(study, relative)
            require(digest(path) == complete['chunks_sha256'][relative], 'Final chunk bytes changed: ' + relative)
            payload = read(path)
            request = dict(config=cfg, method=method, items=chunk)
            require(payload['status'] == 'completed' and payload['request_sha256'] == signature(request), 'Final request mismatch')
            result = payload['result']
            require(result['status'] == 'completed' and payload['result_sha256'] == signature(result), 'Final result changed')
            expected = {(iid, seed) for iid in originals for seed in cfg['solver_seeds']}
            seen = set()
            for row in result['records']:
                pair = (row['instance_id'], row['seed'])
                require(pair in expected and pair not in seen, 'Missing/duplicate/unexpected solver repetition')
                seen.add(pair)
                item = originals[row['instance_id']]
                require(row['method'] == method['id'] and row['kind'] == method['kind'] and row['aliases'] == method['aliases'], 'Frozen method alias mismatch')
                require(row.get('program_sha256') == method.get('program_sha256'), 'Canonical program hash mismatch')
                for field in ('source', 'group', 'nodes', 'distance_convention', 'reference_length'):
                    require(row[field] == item[field], 'Route metadata mismatch: ' + field)
                actual = independent_cost(item['coords'], row['best_tour'], item['distance_convention'])
                error = abs(actual - row['original_length'])
                max_cost_error = max(error, max_cost_error)
                require(error <= 1e-9 * max(1., actual), 'Final route cost mismatch')
                gap = 100. * (actual / item['reference_length'] - 1.)
                require(abs(gap - row['gap_percent']) <= 1e-8, 'Final gap mismatch')
                require(type(row['solver_failed']) is bool, 'Missing failure flag')
                require(type(row['delta_evaluations']) is int and row['delta_evaluations'] >= 0, 'Invalid work count')
                n = int(item['nodes'])
                budget = cfg['exact_work_sweeps'] * n * (n - 3) // 2
                if row['solver_failed']:
                    require(row['fallback'] == 'nn' and bool(row['error']) and row['delta_evaluations'] == 0, 'Unmarked or invalid failure fallback')
                    require(row['best_tour'] == fallback_route(item, row['seed']), 'Failure is not the declared NN fallback')
                else:
                    require(row['fallback'] is None and row['error'] is None, 'Success carries a fallback/error')
                    expected_work = 0 if method['kind'] == 'nn' else budget
                    require(row.get('requested_delta_evaluations') == expected_work, 'Requested work budget mismatch')
                    require(row['delta_evaluations'] <= expected_work, 'Work budget exceeded')
                    if method['kind'] != 'two_opt':
                        require(row['delta_evaluations'] == expected_work, 'Exact work mismatch')
                key = (method['id'], row['instance_id'], row['seed'])
                require(key not in records, 'Route appears in more than one chunk')
                records[key] = dict(instance_id=row['instance_id'], source=item['source'], group=item['group'], nodes=n,
                    method=method['id'], aliases=method['aliases'], seed=row['seed'], original_length=actual,
                    reference_length=item['reference_length'], gap_percent=gap, solver_failed=row['solver_failed'],
                    fallback=row['fallback'], delta_evaluations=row['delta_evaluations'],
                    wall_seconds=finite_nonnegative(row['wall_seconds'], 'route wall'),
                    cpu_seconds=finite_nonnegative(row['cpu_seconds'], 'route CPU'))
            require(seen == expected, 'Solver seed or original missing from chunk')
            worker_cpu = result.get('cpu_seconds')
            chunk_costs.append(dict(path=relative, method=method['id'],
                worker_cpu_seconds=None if worker_cpu is None else finite_nonnegative(worker_cpu, 'worker CPU'),
                worker_wall_seconds=finite_nonnegative(result['wall_seconds'], 'worker wall'),
                subprocess_wall_seconds=finite_nonnegative(result['subprocess_wall_seconds'], 'subprocess wall'),
                worker_failed=bool(result.get('worker_failed', False)), records=len(result['records'])))
            evidence[relative] = complete['chunks_sha256'][relative]
            receipt_path = path.with_suffix('.started.json')
            if receipt_path.exists():
                receipt = read(receipt_path)
                require(receipt['request_sha256'] == signature(request), 'Start receipt request differs')
                evidence[receipt_path.relative_to(study).as_posix()] = digest(receipt_path)
                previous = receipt.get('previous_interrupted_attempt')
                while previous is not None:
                    prior_attempts.append(dict(chunk=relative, attempt=previous['attempt'], at_utc=previous['at_utc']))
                    previous = previous.get('previous_interrupted_attempt')
    expected_count = len(items) * len(methods) * len(cfg['solver_seeds'])
    failures = sum(row['solver_failed'] for row in records.values())
    require(len(records) == expected_count == complete['records'], 'Complete route count mismatch')
    require(complete['original_instances'] == len(items) and complete['unique_methods'] == len(methods), 'Complete method/original count mismatch')
    require(complete['failures'] == failures and complete['completed_chunks'] == len(expected_paths), 'Complete failure/chunk count mismatch')
    attempts = []
    for path in sorted((study / 'attempts').glob('*.json')):
        row = read(path)
        if row['status'] == 'completed':
            finite_nonnegative(row['wall_seconds'], 'coordinator attempt wall')
        attempts.append(row)
        evidence[path.relative_to(study).as_posix()] = digest(path)
    evidence['completed.json'] = digest(study / 'completed.json')
    evidence['schedule_frozen.json'] = digest(study / 'schedule_frozen.json')
    by_method = {}
    for method in methods:
        rows = [row for row in chunk_costs if row['method'] == method['id']]
        by_method[method['id']] = dict(physical_chunks=len(rows),
            known_worker_cpu_seconds=sum(row['worker_cpu_seconds'] or 0. for row in rows),
            worker_cpu_unknown_chunks=sum(row['worker_cpu_seconds'] is None for row in rows),
            subprocess_wall_seconds_sum=sum(row['subprocess_wall_seconds'] for row in rows),
            worker_failed_chunks=sum(row['worker_failed'] for row in rows))
    costs = dict(physical_unique_method_chunks=len(chunk_costs), logical_aliases=len(freeze['aliases']),
        known_worker_cpu_seconds=sum(r['worker_cpu_seconds'] or 0. for r in chunk_costs),
        worker_cpu_unknown_chunks=sum(r['worker_cpu_seconds'] is None for r in chunk_costs),
        worker_wall_seconds_sum=sum(r['worker_wall_seconds'] for r in chunk_costs),
        subprocess_wall_seconds_sum=sum(r['subprocess_wall_seconds'] for r in chunk_costs),
        completed_coordinator_attempt_wall_seconds=sum(r['wall_seconds'] for r in attempts if r['status'] == 'completed'),
        incomplete_coordinator_attempts=[r for r in attempts if r['status'] != 'completed'],
        interrupted_chunk_attempts=prior_attempts, chunks=chunk_costs, by_physical_method=by_method,
        worker_cpu_scope='Physical unique-program and baseline chunks; aliases are not charged again',
        route_cpu_scope='Contained within worker CPU; never add route CPU to worker CPU',
        wall_scope='Worker/subprocess sums overlap under concurrency; coordinator attempt wall is elapsed host time',
        limitations=['Process-import CPU and coordinator CPU are not measured by this evaluator',
                     'Interrupted attempts and killed-worker CPU can be unknown and are not imputed as zero',
                     'Discovery, screening, prior training and external baseline costs are separate'],
        full_project_cost_included=False, full_cpu_accounting_available=False)
    return records, costs, dict(status='passed', routes_repriced=len(records), failures=failures,
        max_route_cost_error=max_cost_error, source_sha256=evidence,
        all_four_screening_repetitions_retained=True, all_five_solver_seeds_retained=True)


def paired_interval(values, groups, cfg, crossed=False):
    """Resample original-instance columns, never solver seeds as independent data."""
    values = np.asarray(values, dtype=float)
    require(values.ndim == 2 and values.shape[0] == 4 and values.shape[1] > 0 and np.isfinite(values).all(), 'Invalid paired contrast matrix')
    require(len(groups) == values.shape[1], 'Bootstrap grouping mismatch')
    strata = [np.flatnonzero(np.asarray(groups) == group) for group in sorted(set(groups))]
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    draws = cfg['bootstrap_draws']
    means = np.empty(draws)
    for draw in range(draws):
        columns = np.concatenate([rng.choice(indices, size=len(indices), replace=True) for indices in strata])
        repetitions = rng.integers(4, size=4) if crossed else np.arange(4)
        means[draw] = values[np.ix_(repetitions, columns)].mean()
    low, high = np.quantile(means, [.025, .975])
    return dict(mean_gap_pp=float(values.mean()), ci95_low=float(low), ci95_high=float(high),
        original_instances=values.shape[1], screening_repetitions=4, solver_seed_handling='five-seed mean within original before resampling',
        bootstrap_draws=draws, bootstrap_seed=cfg['bootstrap_seed'], confidence_level=.95,
        resampling='crossed four screening repetitions and source-group-stratified originals' if crossed else
                   'source-group-stratified originals, conditional on all four frozen selections',
        singleton_strata=[str(group) for group in sorted(set(groups)) if groups.count(group) == 1])


def scopes(items):
    """Fixed reporting groups derived only from source identity and problem size."""
    result = {'all': list(range(len(items)))}
    for field, prefix in [('group', 'group'), ('source', 'source'), ('nodes', 'nodes')]:
        for value in sorted({item[field] for item in items}):
            result[f'{prefix}/{value}'] = [i for i, item in enumerate(items) if item[field] == value]
    return result


def summarize_records(items, freeze, records):
    cfg, primary_aliases = analysis_protocol(freeze)
    solver_seeds = freeze['protocol']['solver_seeds']
    require(solver_seeds == [0, 1, 2, 3, 4], 'All five solver seeds must be retained')
    methods = expected_methods(freeze)
    reporting = scopes(items)
    means, failure_matrices, physical = {}, {}, {}
    for method in methods:
        matrix = np.asarray([[records[(method['id'], item['instance_id'], seed)]['gap_percent']
                              for seed in solver_seeds] for item in items])
        failed = np.asarray([[records[(method['id'], item['instance_id'], seed)]['solver_failed']
                              for seed in solver_seeds] for item in items], dtype=float)
        means[method['id']] = matrix.mean(axis=1)
        failure_matrices[method['id']] = failed
        physical[method['id']] = dict(aliases=method['aliases'], groups={})
        for name, indices in reporting.items():
            measured_routes = [records[(method['id'], items[index]['instance_id'], seed)]
                               for index in indices for seed in solver_seeds]
            physical[method['id']]['groups'][name] = dict(original_instances=len(indices),
                mean_gap_percent=float(means[method['id']][indices].mean()),
                failed_routes=int(failed[indices].sum()), routes=len(indices) * 5,
                failure_rate_percent=float(failed[indices].mean() * 100),
                measured_route_cpu_seconds_sum=sum(row['cpu_seconds'] for row in measured_routes),
                measured_route_wall_seconds_sum=sum(row['wall_seconds'] for row in measured_routes),
                route_cost_scope='Measured per-route subset of chunk costs; killed-worker or interrupted work may be missing')
    matrices, failed_arms, arms = {}, {}, {}
    for arm in ('F', 'E'):
        aliases = [primary_aliases[(arm, seed)] for seed in cfg['screening_seeds']]
        methods_for_repeats = ['program-' + alias['program_sha256'] for alias in aliases]
        matrices[arm] = np.stack([means[method] for method in methods_for_repeats])
        failed_arms[arm] = np.stack([failure_matrices[method] for method in methods_for_repeats])
        arms[arm] = dict(screening_seeds=cfg['screening_seeds'], aliases=aliases,
            distinct_selected_programs=len(set(methods_for_repeats)), groups={})
        for name, indices in reporting.items():
            arms[arm]['groups'][name] = dict(original_instances=len(indices), screening_repetitions=4,
                mean_gap_percent=float(matrices[arm][:, indices].mean()),
                per_screening_seed_mean_gap_percent=matrices[arm][:, indices].mean(axis=1).tolist(),
                logical_routes=len(indices) * 4 * 5, failed_logical_routes=int(failed_arms[arm][:, indices].sum()),
                failure_rate_percent=float(failed_arms[arm][:, indices].mean() * 100))
    contrast = matrices['F'] - matrices['E']
    comparisons = {}
    for name, indices in reporting.items():
        # Exact TSPLIB sizes are descriptive, often with one original. Main
        # inference reports prespecified source groups, sources, and all data.
        difference = contrast[:, indices]
        groups = [items[index]['group'] for index in indices]
        value = dict(mean_gap_pp=float(difference.mean()), original_instances=len(indices),
            per_screening_seed_gap_pp=difference.mean(axis=1).tolist(),
            improved_originals=int((difference.mean(axis=0) < 0).sum()),
            tied_originals=int((difference.mean(axis=0) == 0).sum()),
            worse_originals=int((difference.mean(axis=0) > 0).sum()))
        if not name.startswith('nodes/'):
            value['primary_original_instance_interval'] = paired_interval(difference, groups, cfg)
            if cfg['report_crossed_interval']:
                value['sensitivity_crossed_interval'] = paired_interval(difference, groups, cfg, crossed=True)
        else:
            value['inference'] = 'Descriptive exact-size subgroup; source-group intervals are reported separately'
        comparisons[name] = value
    summary = dict(analysis_protocol=cfg, original_instances=len(items), screening_repetitions=4, solver_seeds=solver_seeds,
        primary_contrast='F-E', primary_budget_multiplier=cfg['primary_budget_multiplier'],
        arms=arms, physical_methods=physical, contrasts=comparisons,
        no_selection_from_final=True, failure_policy='Flagged NN fallbacks remain in all means and intervals',
        weighting='Equal originals within each scope; equal four screening repetitions and equal five solver seeds',
        limitations=['Primary intervals condition on the frozen rule pool and selections',
                    'Four screening repetitions limit the precision of crossed inference',
                    'Negative gaps to supplied continuous-Euclidean reference tours are retained',
                    'Exact-size TSPLIB summaries can contain a single original',
                    'Reported subgroup intervals are descriptive and not multiplicity-adjusted'])
    instance_means = dict(instance_ids=[item['instance_id'] for item in items],
        sources=[item['source'] for item in items], groups=[item['group'] for item in items],
        nodes=[item['nodes'] for item in items], solver_seeds=solver_seeds, aliases=freeze['aliases'],
        physical_method_gap_percent={method: vector.tolist() for method, vector in means.items()},
        physical_method_failed_solver_seeds={method: failed.sum(axis=1).astype(int).tolist()
                                            for method, failed in failure_matrices.items()},
        screening_seeds=cfg['screening_seeds'], arm_gap_percent={arm: matrix.tolist() for arm, matrix in matrices.items()})
    return summary, instance_means


def analyze(prepared, study, freeze_path, output):
    begin = time.perf_counter()
    freeze = read(freeze_path)
    verify_freeze(freeze)
    analysis_protocol(freeze)
    require(freeze['files_sha256'].get('scripts/analyze_final.py') == digest(Path(__file__)),
            'Analysis source must be included in the method freeze before final evaluation')
    prepared = Path(prepared)
    proof = read(prepared / 'completed.json')
    data = prepared / 'instances.jsonl'
    require(proof['status'] == 'completed' and proof['freeze_sha256'] == digest(freeze_path), 'Prepared method freeze mismatch')
    require(proof['data_sha256'] == digest(data) and proof['manifest_sha256'] == freeze['manifest_sha256'], 'Prepared input identity mismatch')
    require(proof['source_checks'] == freeze['source_assets_sha256'], 'Prepared source asset hashes changed')
    items = [json.loads(line) for line in data.read_text(encoding='utf-8').splitlines()]
    require(len(items) == proof['original_instances'] == freeze['protocol']['instances'], 'Final instance count mismatch')
    audit_items(items)
    identity = dict(freeze_sha256=digest(freeze_path), prepared_data_sha256=digest(data))
    records, costs, audit = audit_evaluation(study, items, freeze, identity)
    summary, instance_means = summarize_records(items, freeze, records)
    summary.update(status='passed', at_utc=stamp(), identity=identity, audit=audit, costs=costs,
        analysis_wall_seconds=time.perf_counter() - begin, analysis_source_sha256=digest(Path(__file__)))
    verify_freeze(freeze)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'instance_means.json', instance_means)
    target = out / 'route_metrics.jsonl'
    temp = out / 'route_metrics.jsonl.tmp'
    with temp.open('w', encoding='utf-8') as stream:
        for key in sorted(records):
            stream.write(json.dumps(records[key], allow_nan=False) + '\n')
    temp.replace(target)
    atomic_json(out / 'verification.json', dict(status='passed', identity=identity,
        analyzed_routes=len(records), failures=audit['failures'], no_methods_selected_from_final=True,
        output_sha256={name: digest(out / name) for name in ('summary.json', 'instance_means.json', 'route_metrics.jsonl')}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'study', 'freeze', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.prepared, args.study, args.freeze, args.output)
    primary = summary['contrasts']['all']['primary_original_instance_interval']
    print(json.dumps(dict(status=summary['status'], original_instances=summary['original_instances'],
        primary_F_minus_E_gap_pp=primary['mean_gap_pp'], ci95=[primary['ci95_low'], primary['ci95_high']])))


if __name__ == '__main__':
    main()
