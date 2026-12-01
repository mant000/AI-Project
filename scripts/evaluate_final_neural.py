"""Frozen historical NeuralDirect ensemble, 200 sweeps on all final originals.

Model loading is separate from route service; every online feature, transfer,
inference and selection call is charged inside service. This serial CUDA entry
does no training or model selection. Reference information reaches only scoring.
Completed chunks, including marked NN failures, are immutable on resume.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

for _thread_variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_thread_variable] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np

from prepare_final_inputs import CODE, atomic_json, digest, read, require, signature, stamp, verify_freeze
from evaluate_final import independently_reprice, matrix_state, output_lock
from tsp.solver import run
from tsp_legacy_value.neural_direct import (ARCHITECTURE, ARCHIVE_SHA256, CONFIG_SHA256,
                                           RAW_SHA256, SEEDS, WEIGHT_SHA256)

METHOD = 'neural_direct'
NEURAL_SOURCES = ['scripts/evaluate_final_neural.py', 'src/tsp_legacy_value/__init__.py',
                  'src/tsp_legacy_value/neural_direct.py', 'src/tsp_legacy_value/value_model.py',
                  'src/tsp_legacy_value/provenance.json']


def asset_identity(*, archive=None, weights_root=None, legacy_root=None):
    """Hash existing assets without importing Torch, loading weights or final data.

Paths are relative to the selected model root, so the same verified files can
be moved between hosts. A run cannot switch representations halfway through.
"""
    require(sum(value is not None for value in (archive, weights_root, legacy_root)) == 1,
            'Select exactly one archive, weights_root or legacy_root')
    files = {}
    if archive is not None:
        require(digest(archive) == ARCHIVE_SHA256, 'Frozen model archive hash mismatch')
        files['archive'] = ARCHIVE_SHA256
        representation = 'verified_archive_safetensors'
    elif weights_root is not None:
        root = Path(weights_root)
        if (root / 'trained_models').is_dir():
            root = root / 'trained_models'
        for seed in SEEDS:
            for name, expected in [('model.safetensors', WEIGHT_SHA256[seed]), ('config.json', CONFIG_SHA256[seed])]:
                relative = f'value/stage2/training-v1/transformer-seed{seed}/{name}'
                actual = digest(root / relative)
                require(actual == expected, 'Frozen exported model changed: ' + relative)
                files[relative] = actual
        representation = 'verified_directory_safetensors'
    else:
        root = Path(legacy_root)
        for seed in SEEDS:
            relative = f'checkpoints/stage2/training-v1/transformer-seed{seed}/best.pt'
            actual = digest(root / relative)
            require(actual == RAW_SHA256[seed], 'Frozen original checkpoint changed: ' + relative)
            files[relative] = actual
        representation = 'verified_original_checkpoint'
    return dict(representation=representation, files_sha256=files, ensemble_seeds=list(SEEDS),
                architecture=ARCHITECTURE, asset_sha256=dict(archive=ARCHIVE_SHA256,
                    raw={str(k): v for k, v in RAW_SHA256.items()},
                    weights={str(k): v for k, v in WEIGHT_SHA256.items()},
                    configs={str(k): v for k, v in CONFIG_SHA256.items()}))


def verify_neural_freeze(freeze, model_source):
    """Shared with the timing entry; call before opening prepared final data."""
    base, _, _ = verify_freeze(freeze)
    cfg = freeze.get('neural_protocol', {})
    require(cfg.get('method') == METHOD, 'The historical neural method must be explicit')
    require(cfg.get('instances') == base['instances'] == 1194, 'Neural baseline must cover 1194 originals')
    require(cfg.get('solver_seeds') == base['solver_seeds'] == [0, 1, 2, 3, 4], 'Neural solver seeds changed')
    require(cfg.get('exact_work_sweeps') == base['exact_work_sweeps'] == 200, 'Neural baseline requires 200 sweeps')
    require(cfg.get('device') == 'cuda' and cfg.get('dtype') == 'float32', 'Neural device/dtype changed')
    require(cfg.get('ensemble_seeds') == list(SEEDS) and cfg.get('threshold') == .001 and
            cfg.get('aggregation') == 'equal_fp32_mean_population_std', 'Historical ensemble policy changed')
    require(cfg.get('failure_policy') == 'record_and_nn_fallback', 'Neural fallback must be frozen')
    require(type(cfg.get('chunk_instances')) is int and 1 <= cfg['chunk_instances'] <= 16,
            'Neural chunk size must be 1..16')
    require(type(cfg.get('schedule_seed')) is int, 'Missing neural schedule seed')
    require(set(NEURAL_SOURCES) <= set(freeze['files_sha256']), 'Neural execution dependency omitted from freeze')
    require(freeze.get('neural_assets') == asset_identity(**model_source), 'Frozen neural assets changed')
    return cfg


class ExistingNeural:
    """One persistent model per process; loading failures become marked routes."""
    def __init__(self, model_source, output, attempt):
        self.model_source, self.output, self.attempt = model_source, Path(output), attempt
        self.teacher, self.load_error, self.prepared = None, None, False

    def prepare(self):
        if self.prepared:
            return
        self.prepared = True
        begin, cpu = time.perf_counter(), time.process_time()
        try:
            import torch
            from tsp_legacy_value.neural_direct import NeuralDirect
            torch.set_num_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.use_deterministic_algorithms(True)
            self.teacher = NeuralDirect(**self.model_source, device='cuda', threshold=.001)
            torch.cuda.synchronize(self.teacher.device)
        except Exception:
            self.load_error = traceback.format_exc()
        atomic_json(self.output / 'model_loads' / (self.attempt + '.json'),
            dict(at_utc=stamp(), status='failed' if self.load_error else 'completed', error=self.load_error,
                 wall_seconds=time.perf_counter() - begin, host_cpu_seconds=time.process_time() - cpu,
                 load_profile=None if self.teacher is None else self.teacher.load_profile,
                 checkpoints=None if self.teacher is None else self.teacher.checkpoints,
                 loading_reported_separately_from_service_times=True))

    def reset_profile(self):
        if self.load_error:
            raise RuntimeError('Pinned neural model initialization failed; no retry in this attempt:\n' + self.load_error)
        self.teacher.reset_profile()

    def __call__(self, distances, penalties, state):
        return self.teacher(distances, penalties, state)

    def synchronize(self):
        if self.teacher is not None:
            self.teacher.torch.cuda.synchronize(self.teacher.device)

    @property
    def profile(self):
        return {} if self.teacher is None else dict(self.teacher.profile)


def solve_neural(item, seed, cfg, backend):
    """The callback receives only geometry and solver state, never scoring data."""
    backend.prepare()  # Record model initialization separately from route service.
    begin, cpu = time.perf_counter(), time.process_time()
    state, failed, error, profile = None, False, None, {}
    n = int(item['nodes'])
    budget = cfg['exact_work_sweeps'] * n * (n - 3) // 2
    try:
        backend.reset_profile()
        require(n == len(item['coords']) and 4 <= n <= 500, 'Unsupported neural instance dimension')
        state = matrix_state(item['coords'], seed, item['distance_convention'])
        run(state, budget, rule=backend)
        backend.synchronize()
        profile = dict(backend.profile)
        require(state['delta_evaluations'] == budget, 'Neural solver did not consume its exact work budget')
        require(profile['calls'] == state['penalty_events'], 'Neural decision accounting mismatch')
        tour = state['best_tour'].tolist()
        actual = independently_reprice(item['coords'], tour, item['distance_convention'])
        require(abs(actual - state['best_length']) <= 1e-9 * max(1., abs(actual)), 'Neural independent pricing mismatch')
    except Exception:
        failed, error = True, traceback.format_exc()
        # Preserve partial work/profile, but the scored route is the declared NN.
        profile = dict(backend.profile)
        try:
            backend.synchronize()
        except Exception:
            error += '\nCUDA failure synchronization:\n' + traceback.format_exc()
        fallback = matrix_state(item['coords'], seed, item['distance_convention'])
        tour = fallback['best_tour'].tolist()
        actual = independently_reprice(item['coords'], tour, item['distance_convention'])
    wall, host_cpu = time.perf_counter() - begin, time.process_time() - cpu
    reference = float(item['reference_length'])
    require(np.isfinite(reference) and reference > 0, 'Invalid neural scoring reference')
    return dict(instance_id=item['instance_id'], source=item['source'], group=item['group'],
                nodes=n, seed=seed, method=METHOD, kind='neural_direct', aliases=[METHOD],
                distance_convention=item['distance_convention'], reference_length=reference,
                original_length=actual, gap_percent=100 * (actual / reference - 1), best_tour=tour,
                solver_failed=failed, fallback='nn' if failed else None, error=error,
                requested_delta_evaluations=budget,
                delta_evaluations=0 if state is None else state['delta_evaluations'],
                penalty_events=0 if state is None else state['penalty_events'],
                completed_sweeps=0 if state is None else state['sweeps'], neural_profile=profile,
                online_feature_and_inference_cost_included=True,
                independently_repriced=True, reference_used_only_for_scoring=True,
                wall_seconds=wall, cpu_seconds=host_cpu, service_wall_seconds=wall,
                service_host_cpu_seconds=host_cpu, model_load_cost_reported_separately=True)


def verify_chunk(result, items, cfg):
    expected = {(item['instance_id'], seed): item for item in items for seed in cfg['solver_seeds']}
    require(result.get('status') == 'completed' and len(result['records']) == len(expected), 'Neural chunk incomplete')
    seen = set()
    for row in result['records']:
        key = row['instance_id'], row['seed']
        require(key in expected and key not in seen and row['method'] == METHOD, 'Neural identity/seed mismatch')
        seen.add(key)
        item = expected[key]
        require(row['nodes'] == item['nodes'] and row['distance_convention'] == item['distance_convention'],
                'Neural route objective changed')
        actual = independently_reprice(item['coords'], row['best_tour'], item['distance_convention'])
        require(abs(actual - row['original_length']) <= 1e-9 * max(1., abs(actual)), 'Cached neural route changed')
        require(row['reference_length'] == item['reference_length'], 'Cached neural scoring reference changed')
        require(abs(row['gap_percent'] - 100 * (actual / item['reference_length'] - 1)) < 1e-8, 'Neural gap changed')
        budget = cfg['exact_work_sweeps'] * item['nodes'] * (item['nodes'] - 3) // 2
        require(row['requested_delta_evaluations'] == budget and 0 <= row['delta_evaluations'] <= budget,
                'Neural route budget changed')
        require(type(row['solver_failed']) is bool, 'Missing neural solver failure status')
        require(row['online_feature_and_inference_cost_included'] is True and
                row['reference_used_only_for_scoring'] is True, 'Missing neural service/leakage accounting')
        if row['solver_failed']:
            require(row['fallback'] == 'nn' and bool(row['error']), 'Unmarked neural solver failure')
            nn = matrix_state(item['coords'], row['seed'], item['distance_convention'])['best_tour'].tolist()
            require(row['best_tour'] == nn, 'Neural failure did not use the predeclared NN fallback')
        else:
            require(row['delta_evaluations'] == budget and row['completed_sweeps'] == cfg['exact_work_sweeps'],
                    'Successful neural route did not complete 200 sweeps')
            require(row['neural_profile']['calls'] == row['penalty_events'] and row['fallback'] is None,
                    'Neural decision accounting changed')


def evaluate_items(items, cfg, output, identity, backend_factory, verify_inputs=lambda: None):
    """One serial CUDA process, atomic chunks, immutable successes and failures."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    ordered = [items[int(i)] for i in np.random.default_rng(cfg['schedule_seed']).permutation(len(items))]
    chunks = [ordered[i:i + cfg['chunk_instances']] for i in range(0, len(ordered), cfg['chunk_instances'])]
    schedule = dict(identity=identity, config=cfg, method=METHOD,
                    chunks=[[item['instance_id'] for item in chunk] for chunk in chunks],
                    concurrency=1, numeric_threads=1, numpy=np.__version__, python=sys.version,
                    source_and_size_groups=dict(Counter(item['group'] for item in items)))
    with output_lock(out):
        schedule_path = out / 'schedule_frozen.json'
        if schedule_path.exists():
            require(read(schedule_path) == schedule, 'Neural resume schedule changed')
        else:
            atomic_json(schedule_path, schedule)
        attempt, begin = uuid.uuid4().hex, time.perf_counter()
        backend, results, pending, interrupted = None, [], [], []
        for index, chunk in enumerate(chunks):
            target = out / 'chunks' / f'{index:05d}-{METHOD}.json'
            request = dict(identity=identity, config=cfg, method=METHOD, items=chunk)
            if target.exists():
                old = read(target)
                require(old['request_sha256'] == signature(request), 'Cached neural request changed')
                require(old['result_sha256'] == signature(old['result']), 'Cached neural chunk changed')
                verify_chunk(old['result'], chunk, cfg)
                results.append((target, old['result']))
            else:
                pending.append((target, request))
        completed_path = out / 'completed.json'
        if completed_path.exists():
            old = read(completed_path)
            require(not pending and old['identity'] == identity, 'Completed neural run is incomplete or changed')
            require(old['chunks_sha256'] == {p.relative_to(out).as_posix(): digest(p) for p, _ in sorted(results)},
                    'Completed neural chunk manifest changed')
            require(old['model_loads_sha256'] == {p.relative_to(out).as_posix(): digest(p)
                    for p in sorted((out / 'model_loads').glob('*.json'))}, 'Completed neural model load records changed')
            verify_inputs()
            return old
        attempt_path = out / 'attempts' / (attempt + '.json')
        atomic_json(attempt_path, dict(at_utc=stamp(), status='started', pending_chunks=len(pending),
                                      completed_chunks=len(results), pid=os.getpid(), attempt=attempt))
        try:
            for target, request in pending:
                started_path = target.with_suffix('.started.json')
                lost = read(started_path) if started_path.exists() else None
                if lost:
                    require(lost['request_sha256'] == signature(request), 'Interrupted neural request changed')
                    interrupted.append(str(started_path.relative_to(out)))
                atomic_json(started_path, dict(at_utc=stamp(), attempt=attempt, request_sha256=signature(request),
                                              prior_interrupted_attempt=lost))
                if backend is None:
                    backend = backend_factory(attempt)
                service_begin = time.perf_counter()
                records = [solve_neural(item, seed, cfg, backend)
                           for item in request['items'] for seed in cfg['solver_seeds']]
                result = dict(status='completed', records=records, wall_seconds=time.perf_counter() - service_begin)
                verify_chunk(result, request['items'], cfg)
                atomic_json(target, dict(status='completed', at_utc=stamp(), attempt=attempt,
                                        request_sha256=signature(request), result_sha256=signature(result), result=result))
                results.append((target, result))
                atomic_json(out / 'progress.json', dict(at_utc=stamp(), completed_chunks=len(results),
                    total_chunks=len(chunks), completed_records=sum(len(r['records']) for _, r in results),
                    failures=sum(row['solver_failed'] for _, r in results for row in r['records'])))
                print(json.dumps(dict(chunk=target.name, status='saved',
                                      failures=sum(r['solver_failed'] for r in records))), flush=True)
            verify_inputs()
            records = [row for _, result in results for row in result['records']]
            require(len(records) == len(items) * len(cfg['solver_seeds']), 'Neural final route coverage incomplete')
            all_markers = [read(p) for p in (out / 'chunks').glob('*.started.json')]
            lost_count = sum(marker.get('prior_interrupted_attempt') is not None for marker in all_markers)
            completion = dict(status='completed', at_utc=stamp(), identity=identity,
                original_instances=len(items), methods=[METHOD], solver_seeds=cfg['solver_seeds'],
                records=len(records), failures=sum(r['solver_failed'] for r in records),
                chunks_sha256={p.relative_to(out).as_posix(): digest(p) for p, _ in sorted(results)},
                source_and_size_groups=dict(Counter(item['group'] for item in items)),
                exact_work_sweeps=cfg['exact_work_sweeps'], all_routes_independently_repriced=True,
                no_training_or_model_selection_from_final=True, reference_lengths_and_tours_passed_to_solver=False,
                online_feature_and_inference_cost_included=True, interrupted_chunks_recovered=lost_count,
                all_service_attempt_costs_observed=lost_count == 0,
                service_attempt_cost_caveat='Costs of interrupted unfinished chunks are unknown and not silently zero',
                service_cost_scope='Known service totals include route initialization, online neural decisions and independent repricing; exclude model loading, coordinator work and I/O',
                known_service_wall_seconds=sum(r['service_wall_seconds'] for r in records),
                known_service_host_cpu_seconds=sum(r['service_host_cpu_seconds'] for r in records),
                model_load_records=[p.relative_to(out).as_posix() for p in sorted((out / 'model_loads').glob('*.json'))],
                model_loads_sha256={p.relative_to(out).as_posix(): digest(p) for p in sorted((out / 'model_loads').glob('*.json'))},
                current_attempt_wall_seconds=time.perf_counter() - begin)
            atomic_json(completed_path, completion)
            atomic_json(attempt_path, dict(at_utc=stamp(), status='completed', attempt=attempt,
                                          evaluated_chunks=len(pending), reused_chunks=len(results) - len(pending),
                                          wall_seconds=time.perf_counter() - begin, recovered_interrupted_chunks=interrupted))
            return completion
        except BaseException:
            atomic_json(attempt_path, dict(at_utc=stamp(), status='interrupted', attempt=attempt,
                                          error=traceback.format_exc(), wall_seconds=time.perf_counter() - begin))
            raise


def evaluate(model_source, prepared, freeze_path, output):
    freeze = read(freeze_path)
    cfg = verify_neural_freeze(freeze, model_source)
    prepared = Path(prepared)
    proof = read(prepared / 'completed.json')
    require(proof.get('status') == 'completed' and proof['freeze_sha256'] == digest(freeze_path),
            'Prepared data are not guarded by this complete method/neural freeze')
    path = prepared / 'instances.jsonl'
    require(digest(path) == proof['data_sha256'], 'Prepared neural final data changed')
    items = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    require(len(items) == cfg['instances'] == proof['original_instances'], 'Wrong neural final count')
    require(len({item['instance_id'] for item in items}) == len(items), 'Duplicate neural final identity')
    identity = dict(freeze_sha256=digest(freeze_path), prepared_data_sha256=digest(path),
                    neural_assets_sha256=signature(freeze['neural_assets']))

    def verify_inputs():
        require(digest(freeze_path) == identity['freeze_sha256'] and digest(path) == identity['prepared_data_sha256'],
                'Final inputs changed during neural evaluation')
        verify_neural_freeze(freeze, model_source)

    return evaluate_items(items, cfg, output, identity,
                          lambda attempt: ExistingNeural(model_source, output, attempt), verify_inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model-archive', type=Path)
    source.add_argument('--weights-root', type=Path)
    source.add_argument('--legacy-root', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--describe-assets', action='store_true', help='Hash existing model assets only; no final data')
    args = parser.parse_args()
    model_source = {name: value for name, value in dict(archive=args.model_archive,
                    weights_root=args.weights_root, legacy_root=args.legacy_root).items() if value is not None}
    if args.describe_assets:
        print(json.dumps(asset_identity(**model_source), indent=2))
        return
    if any(value is None for value in (args.prepared, args.freeze, args.output)):
        parser.error('--prepared, --freeze and --output are required for evaluation')
    result = evaluate(model_source, args.prepared, args.freeze, args.output)
    print(json.dumps(dict(status=result['status'], records=result['records'], failures=result['failures'])))


if __name__ == '__main__':
    main()
