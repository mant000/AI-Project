"""Serial, CPU-pinned, conservative nested 1/5-second final timing supplement.

The supplementary freeze must be written before any final values are opened.
One full sweep (including its rule/penalty operation) is atomic. Initialization,
compilation, feature computation, and copying the best-route snapshot count in
the measured trajectory. Only operations completed by a deadline contribute;
late operations are reported, never backdated. This is not a process-stop SLA.
Independent repricing and subprocess startup are evaluation overhead and are
reported outside the per-route search clock. No final outcome selects a method.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np

from prepare_final_inputs import (CODE, REQUIRED_SOURCES, atomic_json, digest,
    read, require, safe_path, signature, stamp, validate_manifest, verify_freeze)
from evaluate_final import collect_methods, independently_reprice, matrix_state, output_lock
from tsp.programs import compile_rule
from tsp.solver import run

TIMING_SOURCES = [*REQUIRED_SOURCES, 'scripts/evaluate_final_timing.py']
SELECTION_GROUPS = ['joshi/50', 'joshi/100', 'joshi/200',
                    'invit/clustered1', 'invit/explosion', 'invit/implosion']


def identity_group(row):
    """Derive source strata from identity metadata, never route outcomes."""
    if row['source'] == 'joshi':
        return 'joshi/' + str(int(row['nodes']))
    if row['source'] == 'invit':
        return 'invit/' + Path(row['source_file']).stem.removeprefix('tsp100_')
    require(row['source'] == 'tsplib', 'Unknown timing identity source')
    return 'tsplib'


def select_timing_identities(manifest, seed=9187):
    """Identity-only historical selection: 16 per six groups, all 42 TSPLIB.

    Calling code may use this before preparing final data to create the
    supplementary freeze. The manifest's full 1194-ID policy is validated.
    """
    originals = validate_manifest(manifest)
    rng = np.random.default_rng(seed)
    selected = []
    for group in SELECTION_GROUPS:
        candidates = sorted([r for r in originals if identity_group(r) == group],
                            key=lambda r: r['instance_id'])
        indices = sorted(int(i) for i in rng.choice(len(candidates), 16, replace=False))
        selected.extend(candidates[i] for i in indices)
    selected.extend(sorted([r for r in originals if r['source'] == 'tsplib'],
                           key=lambda r: r['instance_id']))
    rows = [dict(instance_id=r['instance_id'], source=r['source'], nodes=int(r['nodes']),
                 source_file=r['source_file'], group=identity_group(r)) for r in selected]
    require(len(rows) == len({r['instance_id'] for r in rows}) == 138, 'Timing identity count mismatch')
    return dict(kind='stratified_fixed', seed=seed, per_joshi_or_invit_group=16,
                all_tsplib=True, identities=rows,
                selection='PCG64 choice without replacement from sorted IDs; six groups in fixed declared order')


def verify_timing_freeze(supplement, primary, primary_sha256, code=CODE):
    """Validate both freezes and source bindings before reading prepared values."""
    verify_freeze(primary, code)
    require(supplement.get('status') == 'frozen', 'Timing supplement is not frozen')
    require(supplement.get('primary_freeze_sha256') == primary_sha256, 'Timing primary freeze hash mismatch')
    require(supplement.get('method_changes_after_final_prohibited') is True, 'Missing timing no-retuning commitment')
    require(supplement.get('final_reference_costs_or_solver_results_read_before_freeze') is False,
            'Timing supplement must freeze before opening final values')
    hashes = supplement.get('files_sha256', {})
    require(set(TIMING_SOURCES) <= set(hashes), 'Timing supplement omits executable dependencies')
    for name, expected in hashes.items():
        require(digest(safe_path(code, name)) == expected, 'Timing frozen source hash mismatch: '+name)
    cfg = supplement.get('protocol', {})
    require(cfg.get('instances') == 138 and cfg.get('deadline_seconds') == [1.0, 5.0], 'Timing requires 138 originals and 1/5s')
    require(cfg.get('solver_seeds') == [0, 1, 2, 3, 4], 'Timing requires all five solver seeds')
    require(cfg.get('threads') == 1 and cfg.get('workers') == 1, 'Timing must be single-worker/single-thread')
    require(type(cfg.get('cpu_index')) is int and cfg['cpu_index'] >= 0, 'Freeze one nonnegative CPU index')
    require(type(cfg.get('schedule_seed')) is int, 'Missing deterministic timing schedule seed')
    require(cfg.get('atomic_operation') == 'full_sweep_including_penalty_and_snapshot', 'Unsupported atomic boundary')
    require(cfg.get('initialization_and_compilation_included') is True, 'Timing must charge initialization and compilation')
    require(cfg.get('failure_policy') == 'record_and_keep_last_completed_snapshot', 'Unsupported timing failure policy')
    require(cfg.get('hard_worker_failure_policy') == 'record_all_seed_deadlines_unavailable_no_retry',
            'Hard timing-worker failures must become immutable unavailable results')
    require(cfg.get('external_baselines', []) == [], 'External methods need their own frozen timing protocol')
    require(cfg.get('idle_sample_seconds', 0) >= .1, 'Idle sample must be at least 0.1s')
    for field in ('max_cpu_busy_fraction', 'max_host_busy_fraction'):
        require(0 <= cfg.get(field, -1) <= 1, 'Missing load threshold: '+field)
    require(cfg.get('worker_wall_timeout_seconds', 0) >= 35, 'Worker wall timeout must allow five 5s routes')
    require(cfg.get('worker_cpu_limit_seconds', 0) >= 30, 'Worker CPU limit must allow five 5s routes')
    require(cfg.get('worker_address_space_gib', 0) >= 1, 'Missing worker memory limit')
    selection = supplement.get('timing_selection', {})
    require(selection.get('kind') == 'stratified_fixed' and selection.get('seed') == 9187 and
            selection.get('per_joshi_or_invit_group') == 16 and selection.get('all_tsplib') is True,
            'Historical timing identity-selection rule changed')
    identities = selection.get('identities', [])
    require(len(identities) == len({r['instance_id'] for r in identities}) == 138, 'Need 138 unique frozen timing IDs')
    counts = Counter(identity_group(r) for r in identities)
    require(counts == Counter(dict.fromkeys(SELECTION_GROUPS, 16)) + Counter(tsplib=42), 'Frozen timing strata changed')
    require(supplement.get('manifest_sha256') == primary['manifest_sha256'], 'Timing identity manifest mismatch')
    return cfg


def best_snapshot(state):
    """Copy only feasible best-tour state; this copying is inside the search clock."""
    return dict(best_tour=state['best_tour'].tolist(), original_length=float(state['best_length']),
                delta_evaluations=int(state['delta_evaluations']), penalty_events=int(state['penalty_events']),
                sweeps=int(state['sweeps']), moves=int(state['moves']))


def solve_timed(item, seed, method, cfg, clock=None, rule_factory=None):
    """One nested trajectory with optional future neural-rule integration.

    rule_factory(method, cfg) must return a callable with the existing
    rule(d, p, state) signature, or None for native GLS. Factory execution is
    charged inside initialization. Every callback's features and inference run
    inside the measured sweep/penalty atom. The production caller must freeze
    any added factory implementation and asset hashes before final access.
    The injectable clock exists for deterministic boundary tests only.
    """
    clock = clock or time.perf_counter
    started, cpu = clock(), time.process_time()
    deadlines = sorted(float(x) for x in cfg['deadline_seconds'])
    latest = {d: None for d in deadlines}
    crossings, operations, failed, error = [], 0, False, None
    last_completion = 0.0
    pending_started, pending_kind = 0.0, 'initialization_and_compilation'

    def accept(state, kind, began):
        nonlocal operations, last_completion, pending_started
        snapshot = best_snapshot(state)
        completed = clock()-started
        require(completed >= began, 'Nonmonotonic timing clock')
        operations += 1
        snapshot.update(completed_seconds=completed, operation_index=operations)
        for deadline in deadlines:
            if completed <= deadline:
                latest[deadline] = snapshot
            elif began < deadline:
                crossings.append(dict(deadline_seconds=deadline, operation=kind,
                                      started_seconds=began, completed_seconds=completed,
                                      atomic_overrun_seconds=completed-deadline,
                                      late_update_excluded=True))
        last_completion = completed
        pending_started = None

    try:
        # Both initialization and compile validation are one charged atom.
        state = matrix_state(item['coords'], seed, item['distance_convention'],
                             mode='two_opt' if method['kind']=='two_opt' else 'gls')
        if rule_factory is not None:
            rule = rule_factory(method, cfg)
            require(rule is None or callable(rule), 'Rule factory must return a callable or None')
        else:
            require(method['kind'] in {'program','nn','two_opt','native_gls'},
                    'This method requires an explicitly frozen rule factory')
            rule = compile_rule(method['expression']) if method['kind']=='program' else None
        accept(state, 'initialization_and_compilation', 0.0)
        while method['kind'] != 'nn' and not state['terminated'] and last_completion < deadlines[-1]:
            began = clock()-started
            if began >= deadlines[-1]:
                break
            pending_started, pending_kind = began, 'full_sweep'
            # Native run semantics are unchanged. At a sweep boundary a
            # pending penalty and its feature/rule computation belong to this
            # atom. A late improved tour is never published to the deadline.
            remaining = len(state['pair_i'])-state['cursor']
            run(state, remaining, rule=rule)
            accept(state, 'full_sweep', began)
    except Exception:
        failed, error = True, traceback.format_exc()
    search_wall = clock()-started
    search_cpu = time.process_time()-cpu
    if failed and pending_started is not None:
        for deadline in deadlines:
            if pending_started < deadline < search_wall:
                crossings.append(dict(deadline_seconds=deadline,operation=pending_kind,
                                      started_seconds=pending_started,completed_seconds=search_wall,
                                      atomic_overrun_seconds=search_wall-deadline,
                                      late_update_excluded=True,operation_failed=True))
    records = []
    audit_start = time.perf_counter()
    for deadline in deadlines:
        snap = latest[deadline]
        row = dict(instance_id=item['instance_id'], source=item['source'], group=item['group'],
                   nodes=int(item['nodes']), seed=seed, method=method['id'], kind=method['kind'],
                   program_sha256=method.get('program_sha256'), aliases=method['aliases'],
                   distance_convention=item['distance_convention'], reference_length=float(item['reference_length']),
                   deadline_seconds=deadline, status='available' if snap else 'unavailable',
                   solver_failed=failed, error=error, fallback=None,
                   failure_policy='record_and_keep_last_completed_snapshot')
        if snap:
            actual = independently_reprice(item['coords'], snap['best_tour'], item['distance_convention'])
            require(abs(actual-snap['original_length']) <= 1e-9*max(1.,abs(actual)), 'Timing route repricing mismatch')
            row.update(snap, original_length=actual, gap_percent=100*(actual/item['reference_length']-1),
                       independently_repriced=True)
        else:
            row.update(best_tour=None, original_length=None, gap_percent=None, completed_seconds=None,
                       independently_repriced=False)
        row['atomic_overrun_seconds'] = max([r['atomic_overrun_seconds'] for r in crossings
                                             if r['deadline_seconds']==deadline] or [0.0])
        records.append(row)
    return dict(status='completed', records=records, completed_operations=operations,
                crossings=crossings, search_wall_seconds=search_wall, search_cpu_seconds=search_cpu,
                audit_wall_seconds=time.perf_counter()-audit_start, solver_failed=failed,
                nested_trajectory=True, late_updates_excluded=True)


def worker(request):
    cfg = request['config']
    require(hasattr(os, 'sched_setaffinity'), 'Production timing requires Linux CPU affinity')
    cpu_index = cfg['cpu_index']
    require(cpu_index in os.sched_getaffinity(0), 'Frozen CPU is not available to the worker')
    os.sched_setaffinity(0, {cpu_index})
    import resource
    memory = int(cfg['worker_address_space_gib']*1024**3)
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (int(cfg['worker_cpu_limit_seconds']),)*2)
    begin = time.perf_counter()
    trajectories = [solve_timed(request['item'], seed, request['method'], cfg) for seed in cfg['solver_seeds']]
    return dict(status='completed', trajectories=trajectories, cpu_affinity=sorted(os.sched_getaffinity(0)),
                worker_wall_seconds=time.perf_counter()-begin)


def read_cpu_ticks(cpu_index):
    lines = Path('/proc/stat').read_text().splitlines()
    wanted = {'cpu', 'cpu'+str(cpu_index)}
    values = {}
    for line in lines:
        fields = line.split()
        if fields and fields[0] in wanted:
            # guest time is already included in user/nice, so count only
            # user..steal. Idle plus iowait are not executing our solver.
            ticks = list(map(int, fields[1:9]))
            values[fields[0]] = (sum(ticks), ticks[3]+ticks[4])
    require(set(values)==wanted, 'Cannot read chosen CPU and host utilization')
    return values


def sample_idle(cfg):
    """Observe load before work; never use post-result load to choose a rerun."""
    before = read_cpu_ticks(cfg['cpu_index'])
    time.sleep(cfg['idle_sample_seconds'])
    after = read_cpu_ticks(cfg['cpu_index'])
    busy = {}
    for name in before:
        total=after[name][0]-before[name][0]; idle=after[name][1]-before[name][1]
        require(total > 0, 'CPU utilization interval has no ticks')
        busy[name] = max(0., min(1., 1-idle/total))
    return dict(at_utc=stamp(), sample_seconds=cfg['idle_sample_seconds'], busy_fraction=busy,
                passed=busy['cpu'] <= cfg['max_host_busy_fraction'] and
                       busy['cpu'+str(cfg['cpu_index'])] <= cfg['max_cpu_busy_fraction'])


def execute_task(request):
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        env[name] = '1'
    begin = time.perf_counter()
    command=[sys.executable,str(Path(__file__).resolve()),'--worker']
    receipt=dict(command=command,request_sha256=signature(request),at_utc=stamp(),
                 timeout_seconds=request['config']['worker_wall_timeout_seconds'],
                 numeric_threads=1,returncode=None,stdout=None,stderr=None)
    try:
        proc = subprocess.run(command,input=json.dumps(request,allow_nan=False),
                              capture_output=True,text=True,env=env,timeout=receipt['timeout_seconds'])
        receipt.update(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
        require(proc.returncode==0, 'Timing worker exit '+str(proc.returncode))
        result=json.loads(proc.stdout)
        verify_task(result,request)
        result.update(subprocess_wall_seconds=time.perf_counter()-begin,worker_stderr=proc.stderr)
        return result
    except Exception as exc:
        # KeyboardInterrupt/SystemExit deliberately propagate as operator
        # interruptions. A timeout, resource kill or malformed worker result
        # instead becomes a terminal failed observation, never a best-of retry.
        if isinstance(exc,subprocess.TimeoutExpired):
            def decoded(value):
                return value.decode(errors='replace') if isinstance(value,bytes) else value
            receipt.update(stdout=decoded(exc.stdout),stderr=decoded(exc.stderr),timed_out=True)
        receipt.update(error=traceback.format_exc(),observed_wall_seconds=time.perf_counter()-begin,
                       consumed_cpu_seconds=None,partial_worker_results_available=False)
        return hard_worker_failure(request,receipt)


def hard_worker_failure(request,receipt):
    """No partial stdout is promoted to a timed solution after a hard failure."""
    item,method,cfg=request['item'],request['method'],request['config']
    trajectories=[]
    for seed in cfg['solver_seeds']:
        rows=[]
        for deadline in cfg['deadline_seconds']:
            rows.append(dict(instance_id=item['instance_id'],source=item['source'],group=item['group'],
                nodes=int(item['nodes']),seed=seed,method=method['id'],kind=method['kind'],
                program_sha256=method.get('program_sha256'),aliases=method['aliases'],
                distance_convention=item['distance_convention'],reference_length=float(item['reference_length']),
                deadline_seconds=deadline,status='unavailable',solver_failed=True,
                hard_worker_failure=True,error=receipt['error'],fallback=None,best_tour=None,
                original_length=None,gap_percent=None,completed_seconds=None,independently_repriced=False,
                atomic_overrun_seconds=None,failure_policy='record_all_seed_deadlines_unavailable_no_retry'))
        trajectories.append(dict(status='completed',records=rows,completed_operations=None,crossings=[],
            search_wall_seconds=None,search_cpu_seconds=None,audit_wall_seconds=None,solver_failed=True,
            hard_worker_failure=True,nested_trajectory=True,late_updates_excluded=True))
    return dict(status='completed',trajectories=trajectories,cpu_affinity=None,hard_worker_failure=True,
                worker_receipt=receipt,worker_wall_seconds=None,subprocess_wall_seconds=receipt['observed_wall_seconds'],
                consumed_cpu_seconds=None,hard_worker_failure_policy='record_all_seed_deadlines_unavailable_no_retry')


def verify_task(result, request, require_affinity=True):
    cfg, item, method = request['config'], request['item'], request['method']
    require(result.get('status')=='completed', 'Timing task not completed')
    if require_affinity and not result.get('hard_worker_failure'):
        require(result.get('cpu_affinity')==[cfg['cpu_index']], 'Timing CPU affinity mismatch')
    if result.get('hard_worker_failure'):
        require(result.get('hard_worker_failure_policy')=='record_all_seed_deadlines_unavailable_no_retry' and
                result.get('worker_receipt',{}).get('error') and result['consumed_cpu_seconds'] is None,
                'Hard-worker failure lacks terminal policy/cost receipt')
    trajectories=result['trajectories']
    require(len(trajectories)==len(cfg['solver_seeds']), 'Timing seed coverage mismatch')
    for seed, trajectory in zip(cfg['solver_seeds'],trajectories):
        require(trajectory['nested_trajectory'] and trajectory['late_updates_excluded'], 'Missing nested timing guarantee')
        rows=trajectory['records']
        require([r['deadline_seconds'] for r in rows]==cfg['deadline_seconds'], 'Timing deadline coverage mismatch')
        previous=None
        for row in rows:
            require(row['instance_id']==item['instance_id'] and row['seed']==seed and
                    row['method']==method['id'] and row['aliases']==method['aliases'], 'Timing row identity mismatch')
            require(row['distance_convention']==item['distance_convention'] and
                    row['reference_length']==item['reference_length'], 'Timing objective mismatch')
            require(type(row['solver_failed']) is bool and row['fallback'] is None, 'Missing failure contract')
            if result.get('hard_worker_failure'):
                require(row['solver_failed'] and row['status']=='unavailable' and row.get('hard_worker_failure'),
                        'Hard-worker failure cannot claim an available deadline')
            if row['status']=='available':
                require(0 <= row['completed_seconds'] <= row['deadline_seconds'], 'Late route claimed before deadline')
                actual=independently_reprice(item['coords'],row['best_tour'],item['distance_convention'])
                require(abs(actual-row['original_length']) <= 1e-9*max(1.,abs(actual)), 'Timing parent reprice mismatch')
                require(abs(row['gap_percent']-100*(actual/item['reference_length']-1))<1e-8, 'Timing gap mismatch')
                if previous:
                    require(actual <= previous['original_length']+1e-9 and
                            row['completed_seconds'] >= previous['completed_seconds'], 'Non-nested timing snapshots')
                previous=row
            else:
                require(row['status']=='unavailable' and row['best_tour'] is None and row['original_length'] is None,
                        'Unavailable deadline contains a fabricated route')
                require(previous is None, 'Later deadline lost an already available snapshot')


def evaluate_items(items, primary, supplement, output, identity, task_runner=None, idle_sampler=None,
                   require_affinity=True,post_run_verifier=None):
    """Serial resumable schedule; direct use with synthetic data enables tests."""
    task_runner=task_runner or execute_task
    idle_sampler=idle_sampler or sample_idle
    cfg=supplement['protocol'];out=Path(output);out.mkdir(parents=True,exist_ok=True)
    methods=collect_methods(primary)
    rng=np.random.default_rng(cfg['schedule_seed'])
    ordered=[items[int(i)] for i in rng.permutation(len(items))]
    schedule=dict(identity=identity,methods=methods,protocol=cfg,threads=1,workers=1,
                  instance_order=[i['instance_id'] for i in ordered],python=sys.version,numpy=np.__version__,
                  timing_scope=__doc__)
    with output_lock(out):
        frozen=out/'schedule_frozen.json'
        if frozen.exists():
            require(read(frozen)==schedule, 'Timing resume schedule/environment changed')
        else:
            atomic_json(frozen,schedule)
        tasks=[];results=[]
        for index,item in enumerate(ordered):
            rotation=index % len(methods)
            for method in methods[rotation:]+methods[:rotation]:
                request=dict(config=cfg,item=item,method=method)
                target=out/'tasks'/f'{index:04d}-{method["id"]}.json'
                if target.exists():
                    old=read(target)
                    require(old['request_sha256']==signature(request) and old['result_sha256']==signature(old['result']),
                            'Completed timing task changed')
                    verify_task(old['result'],request,require_affinity)
                    results.append((target,old['result']))
                else:
                    tasks.append((target,request))
        if (out/'completed.json').exists():
            old=read(out/'completed.json')
            require(not tasks and old['identity']==identity, 'Timing completion coverage changed')
            require(old['tasks_sha256']=={p.relative_to(out).as_posix():digest(p) for p,_ in sorted(results)},
                    'Timing completion task hash mismatch')
            if post_run_verifier:
                post_run_verifier()
            return old
        attempt=str(uuid.uuid4());begin=time.perf_counter()
        atomic_json(out/'attempts'/f'{attempt}.json',dict(status='started',at_utc=stamp(),pending_tasks=len(tasks)))
        for target,request in tasks:
            idle=idle_sampler(cfg)
            if not idle['passed']:
                atomic_json(out/'attempts'/f'{attempt}.json',dict(status='waiting_for_idle',at_utc=stamp(),idle=idle,
                            completed_tasks=len(results),next_task=target.name))
                raise RuntimeError('Frozen timing idle-load threshold exceeded; completed tasks retained. Resume when idle.')
            started_path=target.with_suffix('.started.json')
            old_attempt=read(started_path) if started_path.exists() else None
            atomic_json(started_path,dict(status='started',attempt=attempt,at_utc=stamp(),
                request_sha256=signature(request),idle_before=idle,previous_interrupted_attempt=old_attempt))
            try:
                result=task_runner(request)
                verify_task(result,request,require_affinity)
            except Exception:
                atomic_json(out/'attempts'/f'{attempt}-worker-failure.json',dict(status='failed',at_utc=stamp(),
                    task=target.name,error=traceback.format_exc(),prior_completed_tasks_retained=True,
                    elapsed_attempt_wall_seconds=time.perf_counter()-begin))
                raise
            atomic_json(target,dict(status='completed',at_utc=stamp(),attempt=attempt,idle_before=idle,
                        request_sha256=signature(request),result_sha256=signature(result),result=result))
            results.append((target,result))
            print(json.dumps(dict(task=target.name,status='saved')),flush=True)
        rows=[row for _,result in results for trajectory in result['trajectories'] for row in trajectory['records']]
        if post_run_verifier:
            post_run_verifier()
        known_overruns=[r['atomic_overrun_seconds'] for r in rows if r['atomic_overrun_seconds'] is not None]
        completion=dict(status='completed',at_utc=stamp(),identity=identity,original_instances=len(items),
            unique_methods=len(methods),solver_seeds=cfg['solver_seeds'],deadlines_seconds=cfg['deadline_seconds'],
            records=len(rows),failed_records=sum(r['solver_failed'] for r in rows),
            unavailable_deadline_records=sum(r['status']=='unavailable' for r in rows),
            tasks_sha256={p.relative_to(out).as_posix():digest(p) for p,_ in sorted(results)},
            max_atomic_overrun_seconds=max(known_overruns) if known_overruns else None,
            unknown_atomic_overrun_records=sum(r['atomic_overrun_seconds'] is None for r in rows),
            hard_worker_failed_tasks=sum(bool(result.get('hard_worker_failure')) for _,result in results),
            all_available_routes_independently_repriced=True,serial_cpu_affinity=cfg['cpu_index'],
            current_attempt_wall_seconds=time.perf_counter()-begin,no_method_selection_from_final=True,
            shared_host_interference_cannot_be_ruled_out=True,
            incomplete_attempts_cost_policy='All started receipts retained; killed attempts have unknown CPU cost and are never reported as complete cost')
        atomic_json(out/'completed.json',completion)
        atomic_json(out/'attempts'/f'{attempt}.json',dict(status='completed',at_utc=stamp(),evaluated_tasks=len(tasks),
                    wall_seconds=time.perf_counter()-begin))
        return completion


def evaluate(prepared, primary_freeze_path, supplement_path, manifest_path, output):
    primary,supplement=read(primary_freeze_path),read(supplement_path)
    primary_sha,supplement_sha=digest(primary_freeze_path),digest(supplement_path)
    cfg=verify_timing_freeze(supplement,primary,primary_sha)
    require(hasattr(os,'sched_getaffinity') and cfg['cpu_index'] in os.sched_getaffinity(0),
            'Production timing requires the frozen Linux CPU to be available')
    # Identity selection is verified before any prepared final reference/cost read.
    require(digest(manifest_path)==supplement['manifest_sha256'],'Timing manifest hash changed')
    with Path(manifest_path).open(encoding='utf-8',newline='') as stream:
        selection=select_timing_identities(list(csv.DictReader(stream)))
    require(selection==supplement['timing_selection'],'Timing identities differ from frozen random selection')
    prepared=Path(prepared);proof=read(prepared/'completed.json')
    require(proof['status']=='completed' and proof['freeze_sha256']==digest(primary_freeze_path),'Timing prepared primary freeze mismatch')
    data=prepared/'instances.jsonl'
    require(digest(data)==proof['data_sha256'],'Timing prepared data changed')
    wanted={r['instance_id'] for r in selection['identities']}
    items=[]
    with data.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['instance_id'] in wanted:
                items.append(row)
    require(len(items)==len({r['instance_id'] for r in items})==138,'Timing selected inputs missing/duplicated')
    data_sha,manifest_sha=proof['data_sha256'],supplement['manifest_sha256']
    def reverify():
        require(digest(primary_freeze_path)==primary_sha,'Timing primary freeze changed during evaluation')
        require(digest(supplement_path)==supplement_sha,'Timing supplement changed during evaluation')
        require(digest(data)==data_sha,'Timing prepared data changed during evaluation')
        require(digest(manifest_path)==manifest_sha,'Timing manifest changed during evaluation')
        verify_timing_freeze(supplement,primary,primary_sha)
    result=evaluate_items(items,primary,supplement,output,
        dict(primary_freeze_sha256=primary_sha,timing_freeze_sha256=supplement_sha,
             prepared_data_sha256=data_sha,manifest_sha256=manifest_sha),post_run_verifier=reverify)
    reverify()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    for name in ('prepared','freeze','timing-freeze','manifest','output'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin)),allow_nan=False));return
    if any(v is None for v in (args.prepared,args.freeze,args.timing_freeze,args.manifest,args.output)):
        parser.error('--prepared --freeze --timing-freeze --manifest --output are required')
    result=evaluate(args.prepared,args.freeze,args.timing_freeze,args.manifest,args.output)
    print(json.dumps(dict(status=result['status'],records=result['records'],failed_records=result['failed_records'])))


if __name__=='__main__':
    main()
