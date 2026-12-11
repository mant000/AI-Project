"""Reproduce the published tables or independently audit saved final routes.

This public entry point needs no private collector or anonymous-download receipt.
It never calls a solver evaluator, trains a model, or alters a frozen experiment.
`tables` needs Python's standard library and the six restored result archives.
`audit` also needs requirements-cpu.txt and the six hash-bound official inputs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
PUBLICATION = REPO / 'reproduction/final-publication-v1'
FREEZE = 'f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'
TIMING = '6e2c8b1c5b11bb46ef99808e13541e8cb5be8caf1aeb172cd1a35600bd3fda46'
DATA = '7fd3712e365c03d504e342d4139bf94780d97d20aa55652dbe54ec9eb66b6e32'


def read(path):
    """Read a UTF-8 evidence record without executing its contents."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, record):
    """Write an explicit result or retained failure receipt."""
    Path(path).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    """Stream a file hash so raw route files do not need a second memory copy."""
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def require(condition, message):
    """Refuse incomplete or changed inputs before running an analysis."""
    if not condition:
        raise ValueError(message)


def allowed_cpu(requested):
    """Choose a CPU from this process's allowed set, never a host-specific ID."""
    if not hasattr(os, 'sched_getaffinity'):
        require(requested is None, '--cpu needs OS affinity support; omit it on this platform')
        return None
    allowed = sorted(os.sched_getaffinity(0))
    require(bool(allowed), 'No allowed CPU')
    selected = allowed[0] if requested is None else requested
    require(selected in allowed, 'Requested CPU is outside this process affinity set')
    return selected


def resolve_layout(expanded):
    """Resolve each component separately, including read-only directory aliases."""
    expanded = Path(expanded).resolve(strict=True)
    paths = {
        'primary_root': expanded / 'exact_and_primary',
        'supplement_root': expanded / 'cpu_timing_full_audits_figures',
        'references': expanded / 'references/final-references',
        'neural_fixed': expanded / 'neural_fixed/final-neural',
        'neural_timing': expanded / 'neural_timing/final-neural-timing',
    }
    paths = {key: value.resolve(strict=True) for key, value in paths.items()}
    paths.update(
        primary=(paths['primary_root'] / 'final-exact').resolve(strict=True),
        cpu_timing=(paths['supplement_root'] / 'final-timing').resolve(strict=True),
        freeze=(paths['primary_root'] / 'final-freeze-v1/protocol_frozen.json').resolve(strict=True),
        timing=(paths['primary_root'] / 'final-freeze-v1/timing_frozen.json').resolve(strict=True),
    )
    return paths


def verify_inputs(paths):
    """Reuse the original full-export gate and check every frozen source file."""
    spec = importlib.util.spec_from_file_location('full_export_gate', PUBLICATION / 'export_full_final_values.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    primary = exporter.verify_analysis(paths['primary_root'] / 'final-analysis')
    supplement = exporter.verify_analysis(paths['supplement_root'] / 'final-supplement-analysis')
    exporter.validate(primary, supplement)
    require(sha(paths['freeze']) == FREEZE and sha(paths['timing']) == TIMING, 'Frozen protocol changed')
    frozen = read(paths['freeze'])['files_sha256']
    for name, expected in frozen.items():
        require(sha(REPO / name) == expected, 'Frozen scientific source changed: ' + name)
    return {'primary_records': 137310, 'supplement_records': 57000,
            'frozen_source_files_checked': len(frozen), 'freeze_sha256': FREEZE,
            'timing_freeze_sha256': TIMING, 'data_sha256': DATA}


def compare_science(original, rebuilt):
    """Allow only declared top-level run clocks to differ; retain costs/failures."""
    def stable(value):
        return {key: item for key, item in value.items() if key not in ('at_utc', 'analysis_wall_seconds')}
    require(stable(original) == stable(rebuilt), 'Scientific, failure, coverage or cost field changed')


def run(args):
    """Run a deterministic publication workflow in a new output directory."""
    paths = resolve_layout(args.expanded)
    identity = verify_inputs(paths)
    if args.mode == 'audit':
        require(args.runtime is not None, 'audit requires --runtime with six verified official data files')
        args.runtime = args.runtime.resolve(strict=True)
    require(not args.output.exists(), 'Use a new --output directory; previous receipts are preserved')
    selected_cpu = allowed_cpu(args.cpu) if args.mode == 'audit' else None
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    original_affinity = os.sched_getaffinity(0) if selected_cpu is not None else None
    steps = []

    def step(name, command):
        begin = time.perf_counter()
        record = {'stage': name, 'command': [str(x) for x in command]}
        save(args.output / (name + '.started.json'), record)
        with (args.output / (name + '.log')).open('w', encoding='utf-8') as log:
            completed = subprocess.run(record['command'], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        record.update(exit_code=completed.returncode, wall_seconds=time.perf_counter() - begin,
                      log_sha256=sha(args.output / (name + '.log')))
        save(args.output / (name + '.json'), record)
        steps.append(record)
        print(json.dumps({'stage': name, 'exit_code': completed.returncode}), flush=True)
        require(completed.returncode == 0, name + ' failed; see the retained log (no automatic retry)')

    try:
        if selected_cpu is not None:
            os.sched_setaffinity(0, {selected_cpu})
        py = sys.executable
        step('tables', [py, '-B', PUBLICATION / 'export_full_final_values.py',
             '--primary-root', paths['primary_root'], '--supplement-root', paths['supplement_root'],
             '--output', args.output / 'tables'])
        if args.mode == 'audit':
            prepared = args.output / 'prepared'
            step('prepare', [py, '-B', REPO / 'scripts/prepare_final_inputs.py', '--root', args.runtime,
                 '--manifest', REPO / 'configs/final_reserved_manifest.csv', '--freeze', paths['freeze'], '--output', prepared])
            require(read(prepared / 'completed.json')['data_sha256'] == DATA, 'Prepared panel identity changed')
            step('primary', [py, '-B', REPO / 'scripts/analyze_final.py', '--prepared', prepared,
                 '--study', paths['primary'], '--freeze', paths['freeze'], '--output', args.output / 'primary'])
            step('supplements', [py, '-B', REPO / 'scripts/analyze_final_supplements.py', '--prepared', prepared,
                 '--freeze', paths['freeze'], '--timing-freeze', paths['timing'], '--references', paths['references'],
                 '--neural-fixed-work', paths['neural_fixed'], '--cpu-timing', paths['cpu_timing'],
                 '--neural-timing', paths['neural_timing'], '--output', args.output / 'supplements'])
            for old, new in [(paths['primary_root'] / 'final-analysis', args.output / 'primary'),
                             (paths['supplement_root'] / 'final-supplement-analysis', args.output / 'supplements')]:
                proof = read(new / 'verification.json')
                require(proof['status'] == 'passed', 'Rebuilt audit did not pass')
                for name, expected in proof['output_sha256'].items():
                    require(sha(new / name) == expected, 'Rebuilt output hash mismatch: ' + name)
                compare_science(read(old / 'summary.json'), read(new / 'summary.json'))
                for name in ('instance_means.json', 'route_metrics.jsonl'):
                    require(sha(old / name) == sha(new / name), 'Rebuilt scientific record bytes differ: ' + name)
            step('plots', [py, '-B', REPO / 'scripts/plot_final_results.py',
                 '--screening', REPO / 'results/common-pool-screening-v1/summary.json',
                 '--final-analysis', args.output / 'primary', '--output', args.output / 'figures'])
        receipt = {'status': 'passed_saved_result_' + args.mode, 'identity': identity,
                   'mode': args.mode, 'wall_seconds': time.perf_counter() - start, 'cpu_affinity': selected_cpu,
                   'new_solver_or_training_executed': False, 'private_receipts_required': False,
                   'steps': steps, 'helper_sha256': sha(__file__),
                   'scope': 'Saved-result export' if args.mode == 'tables' else
                            'Official input panel rebuilt; original full route audits and plots; saved route bytes unchanged'}
        save(args.output / 'completed.json', receipt)
        return receipt
    except BaseException:
        save(args.output / 'failed.json', {'status': 'failed_no_automatic_retry', 'steps': steps,
             'wall_seconds': time.perf_counter() - start, 'traceback': traceback.format_exc(),
             'new_solver_or_training_executed': False})
        raise
    finally:
        if original_affinity is not None:
            os.sched_setaffinity(0, original_affinity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('tables', 'audit'), default='tables')
    parser.add_argument('--expanded', type=Path, required=True, help='Six restored result archive directories')
    parser.add_argument('--runtime', type=Path, help='Official-source runtime; required only for audit')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--cpu', type=int, help='Optional allowed CPU; audit defaults to the first allowed CPU')
    args = parser.parse_args()
    args.output = args.output.resolve()
    print(json.dumps(run(args)))
