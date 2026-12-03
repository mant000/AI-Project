"""Export descriptive publication tables only after BOTH frozen analyses pass.

Does not run a solver, select a program, change an analysis or impute a route.
E/F/random timing summaries preserve all four aliases, including duplicates.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

FREEZE = 'f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'
TIMING = '6e2c8b1c5b11bb46ef99808e13541e8cb5be8caf1aeb172cd1a35600bd3fda46'
DATA = '7fd3712e365c03d504e342d4139bf94780d97d20aa55652dbe54ec9eb66b6e32'
COMPONENTS = {'references': 17910, 'neural_fixed_work': 5970,
              'cpu_timing': 31740, 'neural_timing': 1380}
SEEDS = [0, 1, 2, 3, 4]


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                   allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def verify_analysis(folder):
    proof = read(folder/'verification.json')
    need(proof.get('status') == 'passed', 'Original full analysis has not passed')
    need(set(proof['output_sha256']) == {'summary.json', 'instance_means.json', 'route_metrics.jsonl'},
         'Incomplete original analysis output grid')
    for name, expected in proof['output_sha256'].items():
        need(sha(folder/name) == expected, 'Analysis output hash mismatch: '+name)
    return proof, read(folder/'summary.json')


def validate(primary, supplement):
    """Header gate is separately testable; failures/missing routes are retained."""
    p, s, summary = primary[0], supplement[0], supplement[1]
    need(p.get('status') == s.get('status') == summary.get('status') == 'passed', 'Both audits required')
    need(p['analyzed_routes'] == 137310 and p['no_methods_selected_from_final'] is True,
         'Primary coverage/no-selection mismatch')
    need(s['scope'] == summary['scope'] == 'all_four_declared_supplements_only', 'Partial audit refused')
    need(set(s['audited_components']) == set(COMPONENTS), 'Missing supplement component')
    need(s['no_methods_selected_from_final'] is True and summary['no_selection_from_final'] is True,
         'Post-final selection refused')
    need({r['component']: r['records'] for r in summary['audit']} == COMPONENTS,
         'Supplement population changed')
    need(all(r['status'] == 'passed' for r in summary['audit']), 'Component audit did not pass')
    need(summary['protocol']['solver_seeds'] == SEEDS and
         summary['protocol']['deadline_seconds'] == [1., 5.], 'Seed/deadline grid changed')
    need(p['identity'] == {'freeze_sha256': FREEZE, 'prepared_data_sha256': DATA}, 'Primary identity changed')
    need(s['identity'] == summary['identity'] == dict(p['identity'], timing_freeze_sha256=TIMING),
         'Supplement identity changed')


def arm_original(rows):
    """One original: equal five seeds within each of four logical selections.

    A missing seed makes the complete-original value None. A conditional value
    remains explicitly separate. Duplicate physical rules retain logical weight.
    """
    need(len(rows) == 4 and all(r['solver_seeds'] == SEEDS for r in rows), 'Four selections/five seeds required')
    values = [r['gap_percent_by_seed'] for r in rows]
    need(all(len(v) == 5 for v in values), 'Wrong seed vector')
    present = [[v for v in vector if v is not None] for vector in values]
    need(all(math.isfinite(v) for group in present for v in group), 'Nonfinite quality')
    full = math.fsum(math.fsum(g)/5 for g in present)/4 if all(len(g) == 5 for g in present) else None
    conditional = [math.fsum(g)/len(g) for g in present if g]
    return dict(mean_gap_percent_all_four_by_five=full,
                conditional_available_only=math.fsum(conditional)/len(conditional) if conditional else None,
                available_logical_seed_runs=sum(map(len, present)),
                failed_logical_seed_runs=sum(r['failed_solver_seeds'] for r in rows))


def arm_tables(means, aliases, metadata):
    lookup = {(r['component'], r['method'], r['deadline_seconds'], r['instance_id']): r for r in means}
    need(len(lookup) == len(means), 'Duplicate instance means')
    results, originals = [], []
    for deadline in (1., 5.):
        per_arm = {}
        for arm in ('E', 'F', 'random'):
            selected = sorted((a for a in aliases if a.get('study') == 'common_pool' and a.get('arm') == arm),
                              key=lambda a: a['screening_seed'])
            need([a['screening_seed'] for a in selected] == [3101, 3102, 3103, 3104], 'Logical aliases missing')
            values = {}
            for instance_id in sorted(metadata):
                rows = [lookup[('cpu_timing', 'program-'+a['program_sha256'], deadline, instance_id)] for a in selected]
                value = arm_original(rows)
                values[instance_id] = value
                originals.append(dict(arm=arm, deadline_seconds=deadline, instance_id=instance_id,
                                      **metadata[instance_id], **value))
            per_arm[arm] = values
            scopes = {'all': list(values)}
            for name in ('source', 'group', 'nodes'):
                for identity, data in metadata.items():
                    scopes.setdefault(name+':'+str(data[name]), []).append(identity)
            for scope, identities in sorted(scopes.items()):
                rows = [values[i] for i in identities]
                full = [r['mean_gap_percent_all_four_by_five'] for r in rows if r['mean_gap_percent_all_four_by_five'] is not None]
                conditional = [r['conditional_available_only'] for r in rows if r['conditional_available_only'] is not None]
                results.append(dict(arm=arm, deadline_seconds=deadline, scope=scope,
                    original_instances=len(rows), complete_four_selection_five_seed_originals=len(full),
                    incomplete_originals=len(rows)-len(full),
                    mean_gap_percent_complete_originals=math.fsum(full)/len(full) if full else None,
                    mean_gap_percent_available_only=math.fsum(conditional)/len(conditional) if conditional else None,
                    logical_seed_runs=len(rows)*20,
                    failed_logical_seed_runs=sum(r['failed_logical_seed_runs'] for r in rows),
                    unavailable_logical_seed_runs=len(rows)*20-sum(r['available_logical_seed_runs'] for r in rows),
                    missing_quality_imputed=False, duplicate_program_selections_preserved=True))
        # Pair within the SAME complete originals; no subtraction of unmatched cell means.
        paired = [(per_arm['F'][i]['mean_gap_percent_all_four_by_five'],
                   per_arm['E'][i]['mean_gap_percent_all_four_by_five']) for i in metadata]
        paired = [(f, e) for f, e in paired if f is not None and e is not None]
        results.append(dict(contrast='F-E', deadline_seconds=deadline, scope='all',
            paired_complete_originals=len(paired), original_instances=len(metadata),
            mean_difference_pp=math.fsum(f-e for f, e in paired)/len(paired) if paired else None,
            descriptive_only=True, inferential_interval=None))
    return results, originals


def export(primary_root, supplement_root, output):
    primary_root, supplement_root, output = map(Path, (primary_root, supplement_root, output))
    pdir, sdir = primary_root/'final-analysis', supplement_root/'final-supplement-analysis'
    primary, supplement = verify_analysis(pdir), verify_analysis(sdir)
    validate(primary, supplement)
    freeze_path, timing_path = (primary_root/'final-freeze-v1'/n for n in ('protocol_frozen.json', 'timing_frozen.json'))
    need(sha(freeze_path) == FREEZE and sha(timing_path) == TIMING, 'Freeze bytes changed')
    frozen, summary = read(freeze_path), supplement[1]
    need(summary['all_frozen_aliases_retained'] == frozen['aliases'] and len(frozen['aliases']) == 85,
         'Historical/manual/common-pool aliases lost')
    need(len(summary['physical_methods']) == 24, 'Physical method grid changed')
    for component, folder, count, tasks in [('cpu_timing', 'final-timing', 31740, 3174),
                                             ('neural_timing', 'final-neural-timing', 1380, 138)]:
        # Neural completion may live in the earlier archive/root.
        path = supplement_root/folder/'completed.json'
        if not path.exists():
            path = primary_root/folder/'completed.json'
        if not path.exists() and component == 'neural_timing':
            continue  # Its independently hash-bound full audit is still required above.
        done = read(path)
        need(done['status'] == 'completed' and done['records'] == count and len(done['tasks_sha256']) == tasks,
             'Timing completion grid changed')
        audit = next(r for r in summary['audit'] if r['component'] == component)
        need(sha(path) == audit['completion_sha256'] and done['solver_seeds'] == SEEDS, 'Timing receipt changed')
    metrics = [json.loads(line) for line in (sdir/'route_metrics.jsonl').read_text('utf-8').splitlines()]
    need(Counter(r['component'] for r in metrics) == Counter(COMPONENTS), 'Audited row grid changed')
    for audit in summary['audit']:
        rows = [r for r in metrics if r['component'] == audit['component']]
        unavailable = sum(not r['available'] for r in rows)
        need(sum(r['solver_failed'] for r in rows) == audit['failed_records'], 'Failure flags lost')
        if audit['component'] in ('cpu_timing', 'neural_timing'):
            need(unavailable == audit['unavailable_records'], 'Missing timing flags lost')
        else:
            # Frozen audit_fixed emits only successfully repriced route records;
            # it has no unavailable_records summary field. Check its explicit rows.
            need(unavailable == 0, 'Fixed-work record lacks its audited route')
    metadata = {}
    for row in metrics:
        if row['component'] == 'cpu_timing':
            data = {k: row[k] for k in ('source', 'group', 'nodes')}
            need(metadata.setdefault(row['instance_id'], data) == data, 'Inconsistent original metadata')
    need(len(metadata) == 138, 'Wrong timing original population')
    arms, originals = arm_tables(read(sdir/'instance_means.json'), frozen['aliases'], metadata)
    logical = []
    for row in summary['tables']:
        method = next((m for m in summary['physical_methods'] if m['id'] == row['method']), None)
        aliases = method['aliases'] if method else [dict(alias=row['method'])]
        for alias in aliases:
            logical.append(dict(row, logical_alias=alias['alias'], alias_metadata=alias,
                                physical_method_shared_do_not_add_costs=True))
    failures = [r for r in metrics if r['solver_failed'] or not r['available']]
    all_cells = [r for r in summary['tables'] if r['scope'] == 'all']
    output.mkdir(parents=True, exist_ok=False)
    sources = {prefix+'/'+name: sha(folder/name) for prefix, folder in
               [('primary', pdir), ('supplements', sdir)] for name in
               ('verification.json', 'summary.json', 'instance_means.json', 'route_metrics.jsonl')}
    save(output/'full_values.json', dict(status='passed_both_original_full_analyses_and_descriptive_export',
        scientific_evaluation_accepted=True, final_delivery_complete=False, primary_identity=primary[0]['identity'],
        supplement_identity=supplement[0]['identity'], audits=summary['audit'], all_physical_overall_cells=all_cells,
        cpu_arm_cells=arms, failure_and_unavailable_rows=failures, source_inputs_sha256=sources,
        aliases_retained=len(frozen['aliases']), physical_methods=summary['physical_methods'],
        selection_from_final=False, timing_arm_policy='equal 5 seeds within each original/selection, equal 4 selections including duplicate programs; complete case requires all20; paired F-E uses intersection',
        descriptive_timing_not_replacement_for_primary_test=True))
    save(output/'all_physical_tables.json', summary['tables'])
    save(output/'all_logical_alias_tables.json', logical)
    save(output/'timing_arm_originals.json', originals)
    save(output/'full_cost_evidence.json', summary['costs'])
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in logical]
    columns = sorted({k for r in flat for k in r})
    with (output/'all_logical_alias_tables.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(flat)
    save(output/'verification.json', dict(status='passed_export_only_not_delivery',
        no_solver_executed=True, both_original_full_analyses_required=True,
        all_failures_and_unavailable_retained=len(failures), physical_supplement_records=len(metrics),
        exporter_sha256=sha(__file__), output_sha256={p.name: sha(p) for p in output.iterdir() if p.is_file()}))
    return read(output/'verification.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary-root', type=Path, required=True)
    parser.add_argument('--supplement-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.primary_root, args.supplement_root, args.output)))


if __name__ == '__main__':
    main()
