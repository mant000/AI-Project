"""Freeze all declared methods and supplementary protocols before final access.

Only historical frozen programs, screening selections, identity metadata and
binary asset hashes are read. No final coordinates/reference costs are parsed.
The historical model, external-reference and timing evaluators verify their
own additional bindings before any final execution.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from prepare_final_inputs import (ASSETS, CODE, REQUIRED_SOURCES, atomic_json,
    digest, read, require, stamp, verify_freeze)
from evaluate_final_timing import TIMING_SOURCES, select_timing_identities, verify_timing_freeze
from analyze_final_supplements import SUPPLEMENT_ANALYSIS
from tsp.programs import canonical_program


def assemble_methods(screening):
    """Retain every historical lineage and all four current primary repetitions."""
    programs, aliases, inputs = {}, [], {}
    for study, relative in [('abc', 'results/abc/frozen_programs.json'),
                             ('adaptation', 'results/adaptation/frozen_programs.json'),
                             ('fragments', 'results/discovery/run/frozen_programs.json')]:
        path = CODE / relative
        inputs[relative] = digest(path)
        for index, row in enumerate(read(path)['programs']):
            p = canonical_program(row['selected_program']['source'])
            require(p['program_sha256'] == row['selected_program']['program_sha256'], 'Historical program changed')
            programs[p['program_sha256']] = p
            metadata = {key: row[key] for key in ('arm', 'feedback_arm', 'generator', 'discovery_seed',
                                                 'optimization_seed') if key in row}
            # Historical arm names are metadata, not members of the new primary comparison.
            if 'arm' in metadata:
                metadata['historical_arm'] = metadata.pop('arm')
            aliases.append(dict(alias=f'{study}/{index:03d}', study=study,
                                program_sha256=p['program_sha256'], **metadata))
    require(len(aliases) == 69, 'Historical lineage coverage changed')
    manual_path = CODE / 'configs/reference_solvers.json'
    inputs['configs/reference_solvers.json'] = digest(manual_path)
    for name, expression in read(manual_path)['manual_rules'].items():
        p = canonical_program(expression)
        programs[p['program_sha256']] = p
        aliases.append(dict(alias='manual/'+name, study='manual', program_sha256=p['program_sha256']))
    path = Path(screening) / 'selections_frozen.json'
    selected = read(path)
    require(selected['final_opened'] is False and selected['evaluation_inputs_opened'] is False,
            'Screening selections were not frozen before evaluation')
    inputs['screening/selections_frozen.json'] = digest(path)
    pool = {row['program_sha256']: row for row in selected['programs']}
    primary = [row for row in selected['selections'] if row['budget_multiplier'] == 4.0]
    require(len(primary) == 12 and {(r['arm'], r['screening_seed']) for r in primary} ==
            {(arm, seed) for arm in ('E', 'F', 'random') for seed in (3101, 3102, 3103, 3104)},
            'Primary selection grid is incomplete')
    for row in primary:
        sha = row['selected_program_sha256']
        p = canonical_program(pool[sha]['source'])
        require(p['program_sha256'] == sha, 'Current frozen program changed')
        programs[sha] = p
        aliases.append(dict(alias=f"common_pool/{row['arm']}/{row['screening_seed']}/budget4",
            study='common_pool', program_sha256=sha, arm=row['arm'],
            screening_seed=row['screening_seed'], budget_multiplier=4.0))
    return programs, aliases, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screening', type=Path, required=True)
    parser.add_argument('--screening-analysis', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--reference-assets', type=Path, required=True)
    parser.add_argument('--neural-assets', type=Path, required=True)
    model = parser.add_mutually_exclusive_group()
    model.add_argument('--model-archive', type=Path)
    model.add_argument('--weights-root', type=Path)
    model.add_argument('--legacy-root', type=Path)
    parser.add_argument('--cpu-index', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Use a new freeze directory; never replace a method freeze')
    summary = read(args.screening_analysis / 'summary.json')
    require(summary['status'] == 'passed' and summary['screening_gate_passed'] is False,
            'This release path is the predeclared no-new-critic branch only')
    require(summary['final_opened'] is False and summary['failed_measurement_tasks'] == 0,
            'Screening evidence is incomplete')
    require(summary['study_completed_sha256'] == digest(args.screening / 'completed.json'),
            'Screening audit does not bind this completed study')
    programs, aliases, method_inputs = assemble_methods(args.screening)
    sources = set(REQUIRED_SOURCES + TIMING_SOURCES)
    sources.update(p.relative_to(CODE).as_posix() for p in (CODE / 'src/tsp_legacy_value').glob('*.py'))
    sources.update(['scripts/freeze_final_methods.py', 'scripts/analyze_final.py',
        'scripts/analyze_final_supplements.py',
        'scripts/evaluate_final_references.py', 'scripts/reference_solvers.py', 'scripts/experiment_io.py',
        'scripts/evaluate_final_neural.py', 'scripts/evaluate_final_neural_timing.py',
        'src/tsp_legacy_value/provenance.json',
        'configs/reference_assets.json', 'configs/reference_asset_hashes.json'])
    files = {name: digest(CODE / name) for name in sorted(sources)}
    manifest = CODE / 'configs/final_reserved_manifest.csv'
    with manifest.open(encoding='utf-8', newline='') as stream:
        timing_selection = select_timing_identities(list(csv.DictReader(stream)))
    # Hashing bytes pins assets; the guarded preparation command parses them later.
    assets = {name: digest(args.source_root / name) for name in ASSETS}
    metadata = read(CODE / 'configs/final_source_files.json')['files']
    for n in (50, 100, 200):
        relative = f'data/tsp/tsp{n}_test_concorde.txt'
        require(assets['data/author_received/'+relative] == metadata[relative]['sha256'], 'Joshi source changed')
    require(assets['data/raw/INViT_data.zip'] == '6dee993a1b24fcdd8555ebf63ccb0451c34b429aa4a5cad2ac36b3e6947d955b', 'INViT source changed')
    require(assets['data/raw/ALL_tsp.tar.gz'] == '0b0b9a2958ea0ac7c854bf2589b37b76b38b27bca04815d86489e4d76fa3ac61', 'TSPLIB archive changed')
    freeze = dict(status='frozen', at_utc=stamp(), method_changes_after_final_prohibited=True,
        final_reference_costs_or_solver_results_read_before_freeze=False,
        programs=programs, aliases=aliases, manifest_sha256=digest(manifest),
        source_assets_sha256=assets, files_sha256=files, method_inputs_sha256=method_inputs,
        screening_analysis_sha256=digest(args.screening_analysis / 'summary.json'),
        critic_decision='Predeclared benefit gate failed; no new critic training',
        protocol=dict(instances=1194, solver_seeds=[0, 1, 2, 3, 4], exact_work_sweeps=200,
            traditional_baselines=['nn', 'two_opt', 'native_gls'], chunk_instances=4,
            schedule_seed=9081, failure_policy='record_and_nn_fallback', max_workers=4,
            worker_address_space_gib=2, worker_cpu_limit_seconds=300, worker_wall_timeout_seconds=360,
            primary_comparison='Fragment-assisted minus endpoint-only at screening multiplier4',
            seed_aggregation='Average five solver seeds per original; retain all four screening repetitions',
            external_baselines=[], deadline_seconds=[],
            analysis=dict(screening_seeds=[3101,3102,3103,3104], primary_left_arm='F', primary_right_arm='E',
                primary_budget_multiplier=4.0, bootstrap_draws=10000, bootstrap_seed=5101,
                confidence_level=.95, primary_resampling='original_instances', stratification='source_group',
                group_weighting='original_instance_count', report_crossed_interval=True)),
        reference_protocol=dict(methods=['lkh1000', 'lehd_greedy', 'lehd_rrc10'], instances=1194,
            solver_seeds=[0,1,2,3,4], runs=1, max_trials=1000, device='cuda',
            failure_policy='record_and_nn_fallback', chunk_instances=4, schedule_seed=9082),
        reference_assets=read(args.reference_assets),
        neural_protocol=dict(method='neural_direct', instances=1194, solver_seeds=[0,1,2,3,4],
            exact_work_sweeps=200, device='cuda', ensemble_seeds=[101,202,303], threshold=.001,
            dtype='float32', aggregation='equal_fp32_mean_population_std',
            failure_policy='record_and_nn_fallback', chunk_instances=4, schedule_seed=9083),
        neural_assets=read(args.neural_assets))
    freeze['supplement_analysis'] = SUPPLEMENT_ANALYSIS
    verify_freeze(freeze)
    from evaluate_final_references import verify_reference_freeze
    from evaluate_final_neural import verify_neural_freeze
    from evaluate_final_neural_timing import verify_neural_timing
    model_source = ({'archive': args.model_archive} if args.model_archive else
                    {'weights_root': args.weights_root} if args.weights_root else
                    {'legacy_root': args.legacy_root or args.source_root})
    verify_reference_freeze(freeze, args.source_root)
    verify_neural_freeze(freeze, model_source)
    primary_bytes = (json.dumps(freeze, indent=2, allow_nan=False)+'\n').encode('utf-8')
    primary_sha256 = hashlib.sha256(primary_bytes).hexdigest()
    timing = dict(status='frozen', at_utc=stamp(),
        primary_freeze_sha256=primary_sha256, manifest_sha256=digest(manifest),
        method_changes_after_final_prohibited=True,
        final_reference_costs_or_solver_results_read_before_freeze=False,
        files_sha256=files, timing_selection=timing_selection,
        protocol=dict(instances=138, deadline_seconds=[1.0, 5.0], solver_seeds=[0,1,2,3,4],
            threads=1, workers=1, cpu_index=args.cpu_index, schedule_seed=9081,
            atomic_operation='full_sweep_including_penalty_and_snapshot',
            initialization_and_compilation_included=True,
            failure_policy='record_and_keep_last_completed_snapshot', external_baselines=[],
            hard_worker_failure_policy='record_all_seed_deadlines_unavailable_no_retry',
            idle_sample_seconds=.25, max_cpu_busy_fraction=.2, max_host_busy_fraction=.2,
            worker_wall_timeout_seconds=60, worker_cpu_limit_seconds=40, worker_address_space_gib=2))
    timing['neural_timing'] = dict(model_residency='one_ensemble_per_serial_service',
        load_and_warmup_outside_route_clock=True, online_costs_inside_route_clock=True,
        warmup_nodes=[50,100,200,500], warmup_seed=77119,
        address_space_limit_gib=None, service_timeout_seconds=7200)
    verify_timing_freeze(timing, freeze, timing['primary_freeze_sha256'])
    verify_neural_timing(timing, freeze, primary_sha256, model_source)
    atomic_json(args.output / 'protocol_frozen.json', freeze)
    require(digest(args.output / 'protocol_frozen.json') == primary_sha256, 'Serialized freeze hash mismatch')
    atomic_json(args.output / 'timing_frozen.json', timing)
    atomic_json(args.output / 'completed.json', dict(status='completed', at_utc=stamp(),
        primary_freeze_sha256=primary_sha256, timing_freeze_sha256=digest(args.output/'timing_frozen.json'),
        logical_aliases=len(aliases), unique_arithmetic_programs=len(programs),
        actual_reference_and_neural_assets_verified=True, final_data_opened=False))
    print(f'Frozen {len(aliases)} logical aliases / {len(programs)} unique arithmetic programs; final data unopened.')


if __name__ == '__main__':
    main()
