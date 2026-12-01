"""Audit shared-pool budget replay and compare frozen selections on fresh originals.

Primary intervals jointly resample screening repetitions and size-stratified
original instances, after averaging solver seeds. A conditional-on-selections
original-instance interval is also reported. Both condition on this generated
pool; four screening repetitions limit precision. The pool-best oracle uses
held-out outcomes and is not deployable.
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np

from run_pool_screening import (read, write, digest, stamp, source_hashes, load_screening,
                                ordered_pairs, replay_arm, balanced_prefix)
from tsp.data import distances, length, validate_tour


def paired_interval(values, nodes, draws, seed, crossed=False):
    """Bootstrap a [screening repetition, original instance] contrast matrix."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('A finite paired matrix is required')
    nodes = np.asarray(nodes)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(nodes == n) for n in sorted(set(nodes.tolist()))]
    means = np.empty(draws)
    for b in range(draws):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        repetitions = rng.integers(values.shape[0], size=values.shape[0]) if crossed else np.arange(values.shape[0])
        means[b] = values[np.ix_(repetitions, indices)].mean()
    lo, hi = np.quantile(means, [.025, .975])
    return dict(mean_gap_pp=float(values.mean()), ci95_low=float(lo), ci95_high=float(hi),
                original_instances=values.shape[1], screening_repetitions=values.shape[0],
                bootstrap_draws=draws, bootstrap_seed=seed,
                resampling='crossed screening seeds and size-stratified originals' if crossed else
                'size-stratified originals, conditional on frozen screening selections')


def summarize(selections, gaps, instance_ids, nodes, cfg):
    """Use only frozen selections; never choose a budget from held-out quality."""
    # Pool-best is a single program for all evaluation instances, not an
    # instance-wise clairvoyant best-of-pool route.
    eligible = [sha for sha, vector in gaps.items() if np.isfinite(vector).all()]
    if not eligible:
        raise ValueError('No rule completed all independent evaluation routes')
    oracle_sha = min(eligible, key=lambda sha: (float(np.mean(gaps[sha])), sha))
    oracle = gaps[oracle_sha]
    summaries = []
    seeds = cfg['screening_seeds']
    draws = cfg['bootstrap_draws']
    bootstrap_seed = cfg['bootstrap_seed']
    primary_multiplier = cfg.get('primary_budget_multiplier', max(cfg['budget_multipliers']))
    for multiplier in cfg['budget_multipliers']:
        current = [r for r in selections if r['budget_multiplier'] == multiplier]
        by_key = {(r['arm'], r['screening_seed']): r for r in current}
        matrices, arms = {}, {}
        for arm in ('E', 'F', 'random'):
            rr = [by_key[(arm, s)] for s in seeds]
            valid = all(r['status'] == 'selected' and r['selected_program_sha256'] in gaps and
                        np.isfinite(gaps[r['selected_program_sha256']]).all() for r in rr)
            arms[arm] = dict(status='evaluated' if valid else 'unavailable',
                             selected_programs=[r.get('selected_program_sha256') for r in rr],
                             mean_charged_cpu_seconds=float(np.mean([r['spent_cpu_seconds'] for r in rr])),
                             mean_unspent_cpu_seconds=float(np.mean([r['unspent_cpu_seconds'] for r in rr])),
                             failures=[dict(screening_seed=r['screening_seed'], selection_status=r['status'],
                                            program_sha256=r.get('selected_program_sha256')) for r in rr
                                       if r['status'] != 'selected' or r.get('selected_program_sha256') not in eligible])
            if valid:
                values = np.stack([gaps[r['selected_program_sha256']] for r in rr])
                matrices[arm] = values
                arms[arm].update(mean_gap_percent=float(values.mean()),
                                 mean_selection_regret_pp=float((values-oracle).mean()),
                                 gap_by_size={str(n):float(values[:, np.asarray(nodes)==n].mean()) for n in sorted(set(nodes))},
                                 per_screening_seed_mean_gap_percent=values.mean(axis=1).tolist())
        result = dict(budget_multiplier=multiplier, primary=multiplier==primary_multiplier,
                      budget_cpu_seconds=current[0]['budget_cpu_seconds'], arms=arms, contrasts={})
        for left, right in [('F', 'E'), ('F', 'random'), ('E', 'random')]:
            if left not in matrices or right not in matrices:
                result['contrasts'][f'{left}-{right}'] = dict(status='unavailable')
                continue
            difference = matrices[left]-matrices[right]
            interval = paired_interval(difference, nodes, draws, bootstrap_seed, crossed=True)
            size_difference = {str(n):float(difference[:, np.asarray(nodes)==n].mean()) for n in sorted(set(nodes))}
            result['contrasts'][f'{left}-{right}'] = dict(status='evaluated', **interval,
                conditional_instance_interval=paired_interval(difference, nodes, draws, bootstrap_seed),
                by_size_gap_pp=size_difference,
                mean_selection_regret_difference_pp=float(difference.mean()),
                per_screening_seed_gap_pp=difference.mean(axis=1).tolist())
        contrast = result['contrasts']['F-E']
        result['screening_gate_passed'] = bool(contrast['status']=='evaluated' and
            contrast['ci95_high'] < 0 and all(v < 0 for v in contrast['by_size_gap_pp'].values()))
        summaries.append(result)
    primary = next(x for x in summaries if x['primary'])
    return dict(budgets=summaries, primary_budget_multiplier=primary_multiplier,
                screening_gate_passed=primary['screening_gate_passed'],
                oracle=dict(program_sha256=oracle_sha, mean_gap_percent=float(oracle.mean()),
                            selection_scope='single pool program minimizing mean on independent evaluation originals',
                            non_deployable=True, eligible_programs=len(eligible), failed_programs=len(gaps)-len(eligible)),
                original_instances=len(instance_ids), screening_repetitions=len(seeds),
                inference=__doc__, final_opened=False)


def analyze(args):
    start = time.perf_counter()
    study = args.study
    complete = read(study/'completed.json')
    protocol = read(study/'protocol_frozen.json')
    cfg = protocol['protocol']
    if protocol['identity']['source_sha256'] != source_hashes():
        raise ValueError('Executed source changed after protocol freeze')
    for field, path in [('protocol_sha256','protocol_frozen.json'), ('selections_sha256','selections_frozen.json'),
                        ('measurements_manifest_sha256','measurements_manifest.json')]:
        if complete[field] != digest(study/path):
            raise ValueError('Completed evidence changed: '+path)
    if complete['evaluation_inputs_sha256'] != digest(args.prepare/'evaluation_instances.json'):
        raise ValueError('Evaluation inputs changed')
    manifest = read(study/'measurements_manifest.json')
    rows = []
    for entry in manifest['files']:
        path = study/entry['path']
        if path.resolve().is_relative_to((study/'measurements').resolve()) is False:
            raise ValueError('Measurement manifest path escaped study')
        if digest(path) != entry['sha256']:
            raise ValueError('Measurement hash changed: '+entry['path'])
        rows.append((entry['path'], read(path)))
    frozen = read(study/'selections_frozen.json')
    budgets = read(study/'budgets_frozen.json')
    programs = frozen['programs']
    all_screen = read(args.prepare/'screening_instances.json')
    if protocol['identity']['screening_inputs_sha256'] != digest(args.prepare/'screening_instances.json'):
        raise ValueError('Screening inputs changed')
    ids = set(budgets['active_screening_ids'])
    screen = [r for r in all_screen if r['instance_id'] in ids]
    records = load_screening(study, screen, programs, cfg['screening_solver_seed'])
    replayed = 0
    for old in frozen['selections']:
        seed = old['screening_seed']
        rng = np.random.default_rng(seed+1000000)
        order = [programs[int(i)]['program_sha256'] for i in rng.permutation(len(programs))]
        if old['arm'] == 'random':
            if old['selected_program_sha256'] != order[0] or old['spent_cpu_seconds'] != 0:
                raise ValueError('Random arm is not the prespecified outcome-free draw')
            continue
        new = replay_arm(old['arm'], old['budget_cpu_seconds'], ordered_pairs(screen, seed), order, records, cfg)
        for key in ('status', 'selected_program_sha256', 'spent_cpu_seconds', 'unspent_cpu_seconds',
                    'ledger', 'fragment_instances', 'endpoint_instances', 'shortlist'):
            if old[key] != new[key]:
                raise ValueError('Budget/selection replay differs: '+key)
        if old['spent_cpu_seconds'] > old['budget_cpu_seconds']+1e-10:
            raise ValueError('Budget overspend')
        replayed += 1
    evaluation = balanced_prefix(read(args.prepare/'evaluation_instances.json'), budgets['evaluation_instances_per_size'])
    instances = {r['instance_id']:r for r in all_screen+evaluation}
    matrices = {iid:distances(r['coords']) for iid,r in instances.items()}
    routes, max_error, seen = 0, 0.0, set()
    evaluation_rows = {}
    for path, row in rows:
        if row['status'] != 'ok' or row['mode']=='bank':
            continue
        item = instances[row['instance_id']]
        if row['mode']=='endpoint':
            outcomes = [(row['best_tour'],row['original_length'])]
        else:
            outcomes = [(b['best_tour'],b['best_length']) for b in row['branches']]
        for tour, saved in outcomes:
            validate_tour(tour,item['nodes'])
            actual = length(np.asarray(tour,dtype=int),matrices[item['instance_id']])
            error = abs(actual-saved)
            max_error=max(max_error,error)
            if error > 1e-10:
                raise ValueError('Route cost mismatch')
            routes+=1
        expected_gap = float(np.mean([100*(v/item['reference_length']-1) for _,v in outcomes]))
        if abs(expected_gap-row['gap_percent'])>1e-10:
            raise ValueError('Gap mismatch')
        if path.startswith('measurements/evaluation/'):
            key=(row['program_sha256'],row['instance_id'],row['solver_seed'])
            if key in seen:
                raise ValueError('Duplicate evaluation outcome')
            seen.add(key)
            evaluation_rows[key]=row['gap_percent']
    instance_ids=[r['instance_id'] for r in evaluation]
    nodes=[int(r['nodes']) for r in evaluation]
    gaps={}
    for p in programs:
        sha=p['program_sha256']
        gaps[sha]=np.asarray([np.mean([evaluation_rows.get((sha,iid,s),float('nan'))
                                      for s in cfg['evaluation_solver_seeds']]) for iid in instance_ids])
    summary=summarize(frozen['selections'],gaps,instance_ids,nodes,cfg)
    summary.update(status='passed',at_utc=stamp(),selections_recomputed=replayed,
                   routes_repriced=routes,max_route_cost_error=max_error,
                   study_completed_sha256=digest(study/'completed.json'),
                   full_measurement_worker_cpu_seconds=complete['full_measurement_worker_cpu_seconds'],
                   failed_measurement_tasks=complete['failed_measurement_tasks'],
                   analysis_wall_seconds=time.perf_counter()-start,
                   selection_overhead_cpu_seconds=sum(r.get('selection_cpu_seconds',0) for r in frozen['selections']),
                   budget_scope='solver-service CPU plus F bank construction; excludes separately reported sorting and common orchestration/IO',
                   primary_gate='F-E crossed screening-seed/size-stratified-original 95% upper limit < 0 and negative mean difference on both sizes')
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/'summary.json',summary)
    # JSON null preserves failed evaluations without silently dropping them.
    write(args.output/'evaluation_instance_means.json',dict(instance_ids=instance_ids,nodes=nodes,
          programs={k:[float(v) if np.isfinite(v) else None for v in values] for k,values in gaps.items()}))
    print('Audit passed; primary screening gate: '+str(summary['screening_gate_passed']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--prepare',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    analyze(parser.parse_args())


if __name__=='__main__':
    main()
