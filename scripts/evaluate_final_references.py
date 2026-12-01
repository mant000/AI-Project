"""Pinned LKH/LEHD final references, separate from equal-work and timed solvers.

The base method freeze must contain reference_protocol, reference_assets, and
all sources below before final preparation. No downloads or parameter selection
occur here. Reference lengths/tours are used only by independent scoring, never
passed to a solver. Completed chunks, including NN fallbacks, are never retried.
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
import numpy as np

from prepare_final_inputs import CODE, atomic_json, digest, read, require, signature, stamp, verify_freeze
from evaluate_final import independently_reprice, matrix_state, output_lock
from tsp.data import distances, validate_tour

METHODS = ['lkh1000', 'lehd_greedy', 'lehd_rrc10']
LKH_COMMIT = '9a51de3161f2746e969f7a2e33220f637da64e54'
LEHD_COMMIT = '274df3c4975384592b60fe7f79fbb2441ce11c15'
REFERENCE_SOURCES = ['scripts/evaluate_final_references.py', 'scripts/reference_solvers.py',
                     'scripts/experiment_io.py', 'configs/reference_assets.json',
                     'configs/reference_asset_hashes.json']


def relative_asset(root, path):
    path, root = Path(path).resolve(), Path(root).resolve()
    require(path.is_relative_to(root) and path.is_file(), 'Reference asset escapes root or is missing')
    return path.relative_to(root).as_posix()


def asset_identity(root):
    """Describe existing verified assets without loading models or final data.

Absolute machine paths are normalized to root-relative names. Metadata may be
regenerated on a new host; the underlying source, weights and binary must match.
"""
    root = Path(root)
    lehd = read(root / 'operations/reference-assets/lehd.json')
    lkh = read(root / 'operations/reference-assets/lkh.json')
    require(lehd['commit'] == LEHD_COMMIT and lkh['lkh_mirror_commit'] == LKH_COMMIT,
            'Unexpected external solver source revision')
    files = {}
    for entry in lehd['files']:
        relative = relative_asset(root, entry['path'])
        actual = digest(root / relative)
        require(actual == entry['sha256'], 'LEHD asset hash mismatch: ' + relative)
        files[relative] = actual
    binary = relative_asset(root, lkh['lkh_binary'])
    require(digest(root / binary) == lkh['lkh_binary_sha256'], 'LKH binary changed')
    files[binary] = digest(root / binary)
    frozen = read(CODE / 'configs/reference_asset_hashes.json')
    for entry in frozen['lkh_source']:
        relative = 'external/lkh3/' + entry['path']
        actual = digest(root / relative)
        require(actual == entry['sha256'], 'LKH source changed: ' + relative)
        files[relative] = actual
    expected_lehd = {}
    for entry in frozen['lehd_files']:
        relative = 'external/lehd/' + entry['url'].split('/single_objective/LEHD/', 1)[1]
        expected_lehd[relative] = entry['sha256']
    require({k: v for k, v in files.items() if k.startswith('external/lehd/')} == expected_lehd,
            'LEHD metadata omitted or changed a pinned source/checkpoint')
    return dict(lehd_commit=LEHD_COMMIT, lkh_mirror_commit=LKH_COMMIT,
                files_sha256=files, lkh_binary=binary,
                base_or_reference_weights_downloaded=False)


def verify_reference_freeze(freeze, root):
    """Run before reading prepared final coordinates or reference costs."""
    base, _, _ = verify_freeze(freeze)
    cfg = freeze.get('reference_protocol', {})
    require(cfg.get('methods') == METHODS, 'All three pinned external methods must be frozen')
    require(cfg.get('instances') == base['instances'] == 1194, 'References must cover all 1194 originals')
    require(cfg.get('solver_seeds') == base['solver_seeds'] == [0, 1, 2, 3, 4], 'Reference seeds changed')
    require(cfg.get('runs') == 1 and cfg.get('max_trials') == 1000, 'LKH search budget changed')
    require(cfg.get('device') == 'cuda', 'Author reference device must be frozen as CUDA')
    require(cfg.get('failure_policy') == 'record_and_nn_fallback', 'Reference fallback must be frozen')
    require(type(cfg.get('chunk_instances')) is int and 1 <= cfg['chunk_instances'] <= 16,
            'Reference chunk size must be 1..16')
    require(type(cfg.get('schedule_seed')) is int, 'Missing reference schedule seed')
    require(set(REFERENCE_SOURCES) <= set(freeze['files_sha256']), 'Reference execution dependency omitted from freeze')
    require(freeze.get('reference_assets') == asset_identity(root), 'Frozen reference assets changed')
    return cfg


def child_cpu():
    if os.name == 'nt':
        return None
    import resource
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


class ExistingReferences:
    """Use existing pinned wrappers; one persistent LEHD load, serial solves."""
    def __init__(self, root, output, attempt):
        self.root, self.output, self.attempt = Path(root), Path(output), attempt
        self.model, self.load_error = None, None

    def prepare(self, method):
        """Model initialization is recorded once, outside individual route service."""
        if method == 'lkh1000':
            return
        if self.model is None and self.load_error is None:
            begin, cpu = time.perf_counter(), time.process_time()
            try:
                import torch
                from reference_solvers import LEHDReference
                torch.set_num_threads(1)
                self.model = LEHDReference(self.root, 'cuda')
                torch.cuda.synchronize()
            except Exception:
                self.load_error = traceback.format_exc()
            atomic_json(self.output / 'model_loads' / (self.attempt + '.json'),
                        dict(at_utc=stamp(), status='failed' if self.load_error else 'completed',
                             error=self.load_error, wall_seconds=time.perf_counter() - begin,
                             parent_cpu_seconds=time.process_time() - cpu,
                             device='cuda', loading_reported_separately_from_service_times=True))

    def solve(self, method, coords, seed, distance_mode):
        # The signature intentionally cannot receive a reference length/tour.
        if method == 'lkh1000':
            from reference_solvers import lkh_solve
            return lkh_solve(self.root, coords, seed, distance_mode=distance_mode, max_trials=1000)
        if self.load_error is not None:
            raise RuntimeError('Pinned LEHD model initialization failed; no retry in this attempt:\n' + self.load_error)
        return self.model.solve(coords, seed, rrc_budget=0 if method == 'lehd_greedy' else 10,
                                distance_mode=distance_mode)


def solve_reference(item, seed, method, backend):
    """Score on the original objective; retain failed routes as marked NN."""
    if hasattr(backend, 'prepare'):
        backend.prepare(method)
    begin, cpu, children = time.perf_counter(), time.process_time(), child_cpu()
    failed, error, details = False, None, {}
    try:
        require(method in METHODS, 'Unknown external reference')
        convention = item['distance_convention']
        require(convention in {'continuous_euclidean', 'tsplib_euc_2d'}, 'Unknown reference objective')
        if method == 'lkh1000':
            scale = 1 if convention == 'tsplib_euc_2d' else 1000000
            matrix = distances(item['coords'], convention)
            maximum = float(np.floor(matrix * scale + .5).max())
            require(np.isfinite(maximum) and maximum * 100 < 2 ** 31 - 1,
                    'Frozen LKH integer scale violates the 32-bit cost guard')
        # Copy geometry so the backend cannot mutate the scoring objective.
        details = backend.solve(method, np.asarray(item['coords'], dtype=float).copy().tolist(), seed, convention)
        tour = details['best_tour']
        actual = independently_reprice(item['coords'], tour, convention)
        require(abs(actual - details['original_length']) <= 1e-9 * max(1., abs(actual)),
                'External wrapper and independent scalar pricing disagree')
        if method == 'lkh1000':
            require(details['max_trials'] == 1000 and details['integer_input_scale'] == scale,
                    'LKH search or quantization protocol changed')
        else:
            require(details['rrc_budget'] == (0 if method == 'lehd_greedy' else 10), 'LEHD RRC budget changed')
            require(details['model_input_reference_tour'] is False, 'Reference tour leaked to the neural solver')
            require(details['tsplib_global_minmax_normalization'] == (convention == 'tsplib_euc_2d'),
                    'LEHD coordinate normalization differs from the frozen wrapper')
    except Exception:
        failed, error = True, traceback.format_exc()
        state = matrix_state(item['coords'], seed, item['distance_convention'])
        tour = state['best_tour'].tolist()
        actual = independently_reprice(item['coords'], tour, item['distance_convention'])
    reference = float(item['reference_length'])
    require(np.isfinite(reference) and reference > 0, 'Invalid scoring reference')
    after_children = child_cpu()
    return dict(instance_id=item['instance_id'], source=item['source'], group=item['group'],
                nodes=int(item['nodes']), seed=seed, method=method, distance_convention=item['distance_convention'],
                reference_length=reference, original_length=actual, gap_percent=100 * (actual / reference - 1),
                best_tour=list(tour), solver_failed=failed, fallback='nn' if failed else None, error=error,
                solver_details=details, independently_repriced=True, reference_used_only_for_scoring=True,
                service_wall_seconds=time.perf_counter() - begin, service_parent_cpu_seconds=time.process_time() - cpu,
                waited_child_cpu_seconds=None if children is None else after_children - children,
                compute_scope='Own external search budget; not matched 200-sweep work or 1/5-second deadlines')


def verify_chunk(result, items, seeds, method):
    expected = {(item['instance_id'], seed): item for item in items for seed in seeds}
    require(result.get('status') == 'completed' and len(result['records']) == len(expected), 'Reference chunk incomplete')
    seen = set()
    for row in result['records']:
        key = row['instance_id'], row['seed']
        require(key in expected and key not in seen and row['method'] == method, 'Reference identity/seed mismatch')
        seen.add(key)
        item = expected[key]
        require(row['nodes'] == item['nodes'] and row['distance_convention'] == item['distance_convention'],
                'Reference route objective changed')
        actual = independently_reprice(item['coords'], row['best_tour'], item['distance_convention'])
        require(abs(actual - row['original_length']) <= 1e-9 * max(1., abs(actual)), 'Cached reference route changed')
        require(row['reference_length'] == item['reference_length'], 'Cached scoring reference changed')
        require(abs(row['gap_percent'] - 100 * (actual / item['reference_length'] - 1)) < 1e-8, 'Reference gap changed')
        require(type(row['solver_failed']) is bool, 'Missing external solver failure status')
        if row['solver_failed']:
            require(row['fallback'] == 'nn' and bool(row['error']), 'Unmarked external failure')
            nn = matrix_state(item['coords'], row['seed'], item['distance_convention'])['best_tour'].tolist()
            require(row['best_tour'] == nn, 'Failure did not use the predeclared NN fallback')


def evaluate_items(items, cfg, output, identity, backend_factory, verify_inputs=lambda: None):
    """Synthetic/production driver; immutable deterministic chunks, no selection."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    ordered = [items[int(i)] for i in np.random.default_rng(cfg['schedule_seed']).permutation(len(items))]
    chunks = [ordered[i:i + cfg['chunk_instances']] for i in range(0, len(ordered), cfg['chunk_instances'])]
    schedule = dict(identity=identity, config=cfg, methods=METHODS,
                    chunks=[[item['instance_id'] for item in chunk] for chunk in chunks],
                    concurrency=1, numeric_threads=1, numpy=np.__version__, python=sys.version,
                    source_and_size_groups=dict(Counter(item['group'] for item in items)))
    with output_lock(out):
        schedule_path = out / 'schedule_frozen.json'
        if schedule_path.exists():
            require(read(schedule_path) == schedule, 'External resume schedule changed')
        else:
            atomic_json(schedule_path, schedule)
        attempt, begin = uuid.uuid4().hex, time.perf_counter()
        backend, results, pending, interrupted = None, [], [], []
        for index, chunk in enumerate(chunks):
            rotation = index % len(METHODS)
            for method in METHODS[rotation:] + METHODS[:rotation]:
                target = out / 'chunks' / f'{index:05d}-{method}.json'
                request = dict(identity=identity, config=cfg, method=method, items=chunk)
                if target.exists():
                    old = read(target)
                    require(old['request_sha256'] == signature(request), 'Cached external request changed')
                    require(old['result_sha256'] == signature(old['result']), 'Cached external chunk changed')
                    verify_chunk(old['result'], chunk, cfg['solver_seeds'], method)
                    results.append((target, old['result']))
                else:
                    pending.append((target, request))
        completed_path = out / 'completed.json'
        if completed_path.exists():
            old = read(completed_path)
            require(not pending and old['identity'] == identity, 'Completed reference run is incomplete or changed')
            require(old['chunks_sha256'] == {p.relative_to(out).as_posix(): digest(p) for p, _ in sorted(results)},
                    'Completed external chunk manifest changed')
            require(old['model_loads_sha256'] == {p.relative_to(out).as_posix(): digest(p)
                    for p in sorted((out / 'model_loads').glob('*.json'))}, 'Completed external model load records changed')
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
                    require(lost['request_sha256'] == signature(request), 'Interrupted external request changed')
                    interrupted.append(str(started_path.relative_to(out)))
                atomic_json(started_path, dict(at_utc=stamp(), attempt=attempt, request_sha256=signature(request),
                                              prior_interrupted_attempt=lost))
                if backend is None:
                    backend = backend_factory(attempt)
                service_begin = time.perf_counter()
                records = [solve_reference(item, seed, request['method'], backend)
                           for item in request['items'] for seed in cfg['solver_seeds']]
                result = dict(status='completed', records=records, wall_seconds=time.perf_counter() - service_begin)
                verify_chunk(result, request['items'], cfg['solver_seeds'], request['method'])
                atomic_json(target, dict(status='completed', at_utc=stamp(), attempt=attempt,
                                        request_sha256=signature(request), result_sha256=signature(result), result=result))
                results.append((target, result))
                print(json.dumps(dict(chunk=target.name, status='saved',
                                      failures=sum(r['solver_failed'] for r in records))), flush=True)
            verify_inputs()
            records = [row for _, result in results for row in result['records']]
            expected = len(items) * len(cfg['solver_seeds']) * len(METHODS)
            require(len(records) == expected, 'External final route coverage is incomplete')
            all_markers = [read(p) for p in (out / 'chunks').glob('*.started.json')]
            lost_count = sum(marker.get('prior_interrupted_attempt') is not None for marker in all_markers)
            completion = dict(status='completed', at_utc=stamp(), identity=identity,
                original_instances=len(items), methods=METHODS, solver_seeds=cfg['solver_seeds'],
                records=len(records), failures=sum(r['solver_failed'] for r in records),
                chunks_sha256={p.relative_to(out).as_posix(): digest(p) for p, _ in sorted(results)},
                source_and_size_groups=dict(Counter(item['group'] for item in items)),
                all_routes_independently_repriced=True, no_method_selection_from_final=True,
                reference_lengths_and_tours_passed_to_solvers=False, external_baselines_completed=True,
                matched_work_or_wall_clock_budgets=False, interrupted_chunks_recovered=lost_count,
                all_service_attempt_costs_observed=lost_count == 0,
                service_attempt_cost_caveat='Costs of externally interrupted unfinished chunks are unknown and not silently zero',
                service_cost_scope='Known service totals include route execution and scoring; exclude model loading, coordinator work and I/O',
                waited_child_cpu_available=all(r['waited_child_cpu_seconds'] is not None for r in records),
                known_service_wall_seconds=sum(r['service_wall_seconds'] for r in records),
                known_service_parent_cpu_seconds=sum(r['service_parent_cpu_seconds'] for r in records),
                known_waited_child_cpu_seconds=sum(r['waited_child_cpu_seconds'] or 0 for r in records),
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


def evaluate(root, prepared, freeze_path, output):
    freeze = read(freeze_path)
    cfg = verify_reference_freeze(freeze, root)
    prepared = Path(prepared)
    proof = read(prepared / 'completed.json')
    require(proof.get('status') == 'completed' and proof['freeze_sha256'] == digest(freeze_path),
            'Prepared data are not guarded by this complete method/reference freeze')
    path = prepared / 'instances.jsonl'
    require(digest(path) == proof['data_sha256'], 'Prepared final data changed')
    items = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    require(len(items) == cfg['instances'] == proof['original_instances'], 'Wrong external final count')
    require(len({item['instance_id'] for item in items}) == len(items), 'Duplicate external final identity')
    identity = dict(freeze_sha256=digest(freeze_path), prepared_data_sha256=digest(path),
                    reference_assets_sha256=signature(freeze['reference_assets']))

    def verify_inputs():
        require(digest(freeze_path) == identity['freeze_sha256'] and digest(path) == identity['prepared_data_sha256'],
                'Final inputs changed during external evaluation')
        verify_reference_freeze(freeze, root)

    return evaluate_items(items, cfg, output, identity,
                          lambda attempt: ExistingReferences(root, output, attempt), verify_inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--describe-assets', action='store_true', help='Hash existing assets only; reads no final data')
    args = parser.parse_args()
    if args.describe_assets:
        print(json.dumps(asset_identity(args.root), indent=2))
        return
    if any(value is None for value in (args.prepared, args.freeze, args.output)):
        parser.error('--prepared, --freeze and --output are required for evaluation')
    result = evaluate(args.root, args.prepared, args.freeze, args.output)
    print(json.dumps(dict(status=result['status'], records=result['records'], failures=result['failures'])))


if __name__ == '__main__':
    main()
