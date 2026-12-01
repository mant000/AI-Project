"""Persistent-ensemble NeuralDirect supplement to the frozen 1/5s timing study.

The CPU arithmetic/GLS timing driver is unchanged. This driver evaluates the
same 138 identities, five seeds, pinned CPU and conservative atomic deadlines
with one resident CUDA ensemble. Model loading and fixed synthetic warmup are
outside route clocks and separately recorded. Online features, transfers,
inference and selection are inside each sweep's clock. GPU assistance is an
additional resource, not an equal-CPU-compute treatment.
"""
import argparse
from contextlib import contextmanager
import copy
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import numpy as np

from prepare_final_inputs import CODE, atomic_json, digest, read, require, signature, stamp
from evaluate_final import matrix_state, output_lock
from evaluate_final_timing import (TIMING_SOURCES, sample_idle, select_timing_identities,
                                   solve_timed, verify_task, verify_timing_freeze)

NEURAL_TIMING_SOURCES = [*TIMING_SOURCES, 'scripts/evaluate_final_neural_timing.py',
    'scripts/evaluate_final_neural.py', 'src/tsp_legacy_value/__init__.py',
    'src/tsp_legacy_value/value_model.py', 'src/tsp_legacy_value/neural_direct.py',
    'src/tsp_legacy_value/provenance.json']
METHOD = dict(id='neural_direct',kind='neural_direct',aliases=[dict(alias='neural_direct')])


def verify_neural_timing(supplement, primary, primary_sha256, model_source):
    """Bind the same neural protocol/assets as the independent exact-work driver."""
    verify_timing_freeze(supplement,primary,primary_sha256)
    require(set(NEURAL_TIMING_SOURCES) <= set(supplement['files_sha256']),
            'Neural timing supplement omits source dependencies')
    from evaluate_final_neural import verify_neural_freeze
    neural_cfg=verify_neural_freeze(primary,model_source)
    require(neural_cfg['device']=='cuda','Neural timing freezes CUDA assistance')
    cfg=supplement.get('neural_timing',{})
    require(cfg.get('model_residency')=='one_ensemble_per_serial_service','Neural ensemble must remain resident')
    require(cfg.get('load_and_warmup_outside_route_clock') is True and
            cfg.get('online_costs_inside_route_clock') is True,'Neural timing scope is not explicit')
    require(cfg.get('warmup_nodes')==[50,100,200,500] and cfg.get('warmup_seed')==77119,
            'Neural warmup must use the frozen synthetic dimensions and seed')
    require('address_space_limit_gib' in cfg and cfg['address_space_limit_gib'] is None,
            'CUDA timing must not inherit the 2GiB CPU-worker AS limit')
    require(cfg.get('service_timeout_seconds',0)>=3600,'Service limit must allow all 138 five-seed trajectories')
    return neural_cfg


@contextmanager
def pinned_cpu(cpu_index):
    require(hasattr(os,'sched_getaffinity'),'Production neural timing requires Linux affinity')
    original=os.sched_getaffinity(0)
    require(cpu_index in original,'Frozen timing CPU is unavailable')
    os.sched_setaffinity(0,{cpu_index})
    try:
        yield
    finally:
        os.sched_setaffinity(0,original)


def process_memory():
    """Record the effective CUDA-compatible process limits without changing them."""
    import resource
    limit=resource.getrlimit(resource.RLIMIT_AS)
    require(limit[0]==resource.RLIM_INFINITY,'CUDA service requires an unlimited RLIMIT_AS; remove inherited CPU-worker limit')
    values={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmPeak:','VmSize:')):
            key,value=line.split(':',1);values[key]=value.strip()
    values.update(rlimit_as='unlimited',rlimit_cpu=list(resource.getrlimit(resource.RLIMIT_CPU)),
                  no_gpu_process_address_space_limit_applied=True)
    return values


def load_teacher(primary, supplement, model_source):
    """One model load and fixed synthetic warmup for an entire resumed service."""
    import torch
    from tsp_legacy_value.neural_direct import NeuralDirect
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        require(torch.get_num_interop_threads()==1,'Torch interop threads already initialized differently')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    process_before=process_memory()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    teacher=NeuralDirect(**model_source,device=primary['neural_protocol']['device'],
                         threshold=primary['neural_protocol']['threshold'])
    load_wall=time.perf_counter()-begin
    warmup=supplement['neural_timing'];warm_begin=time.perf_counter()
    rng=np.random.default_rng(warmup['warmup_seed'])
    warm_rows=[]
    for n in warmup['warmup_nodes']:
        state=matrix_state(rng.uniform(size=(n,2)),0,'continuous_euclidean')
        tour=state['tour'];nxt=np.roll(tour,-1)
        teacher.reset_profile()
        teacher(state['distance'][tour,nxt],state['penalties'][tour,nxt],state)
        warm_rows.append(dict(nodes=n,profile=copy.deepcopy(teacher.profile)))
    torch.cuda.synchronize()
    profile=dict(load_profile=teacher.load_profile,load_wall_including_constructor_seconds=load_wall,
                 warmup_wall_seconds=time.perf_counter()-warm_begin,warmup=warm_rows,
                 synthetic_warmup_only=True,model_loads_in_service=1,checkpoints=teacher.checkpoints,
                 memory_before=process_before,memory_after=process_memory(),
                 cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                 cuda_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                 torch_version=torch.__version__,cuda_version=torch.version.cuda,
                 gpu_name=torch.cuda.get_device_name(),tf32=False,deterministic_algorithms=True,
                 cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    teacher.reset_profile()
    return teacher,profile


def timed_neural_task(item,teacher,cfg):
    """All five seeds reuse exactly the same resident teacher object."""
    trajectories=[]
    def factory(method,protocol):
        teacher.reset_profile()
        return teacher
    for seed in cfg['solver_seeds']:
        trajectory=solve_timed(item,seed,METHOD,cfg,rule_factory=factory)
        # Callback profiling spans all actual operations, including a final
        # atom that crossed a deadline; it is not truncated to reported quality.
        trajectory['neural_online_profile']=copy.deepcopy(teacher.profile)
        trajectory['online_profile_includes_late_atomic_work']=True
        trajectories.append(trajectory)
    return dict(status='completed',trajectories=trajectories,
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                resident_ensemble_reused_for_all_seeds=True)


def evaluate_items(items,primary,supplement,output,identity,model_source=None,
                   teacher_loader=None,idle_sampler=None,task_runner=None,require_affinity=True,
                   post_run_verifier=None):
    """Serial persistent-model driver, with dependency injection for synthetic tests."""
    teacher_loader=teacher_loader or (lambda:load_teacher(primary,supplement,model_source))
    idle_sampler=idle_sampler or sample_idle
    task_runner=task_runner or timed_neural_task
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    cfg=supplement['protocol'];extra=supplement['neural_timing']
    rng=np.random.default_rng(cfg['schedule_seed'])
    ordered=[items[int(i)] for i in rng.permutation(len(items))]
    schedule=dict(identity=identity,method=METHOD,protocol=cfg,neural_timing=extra,
                  neural_protocol=primary['neural_protocol'],neural_assets=primary['neural_assets'],
                  instance_order=[r['instance_id'] for r in ordered],workers=1,threads=1,
                  python=sys.version,numpy=np.__version__,scope=__doc__)
    with output_lock(out):
        frozen=out/'schedule_frozen.json'
        if frozen.exists():
            require(read(frozen)==schedule,'Neural timing resume schedule/environment changed')
        else:
            atomic_json(frozen,schedule)
        tasks=[];results=[]
        for index,item in enumerate(ordered):
            target=out/'tasks'/f'{index:04d}-neural_direct.json'
            request=dict(config=cfg,item=item,method=METHOD)
            if target.exists():
                old=read(target)
                require(old['request_sha256']==signature(request) and old['result_sha256']==signature(old['result']),
                        'Completed neural timing task changed')
                verify_task(old['result'],request,require_affinity)
                results.append((target,old['result']))
            else:
                tasks.append((target,request))
        if (out/'completed.json').exists():
            previous=read(out/'completed.json')
            require(not tasks and previous['identity']==identity and
                    previous['tasks_sha256']=={p.relative_to(out).as_posix():digest(p) for p,_ in sorted(results)},
                    'Neural timing completion changed')
            require(previous['services_sha256']=={p.relative_to(out).as_posix():digest(p)
                    for p in sorted((out/'services').glob('*.json'))},'Neural timing model-service records changed')
            if post_run_verifier:
                post_run_verifier()
            return previous
        attempt=str(uuid.uuid4());started=time.perf_counter()
        receipt=out/'attempts'/f'{attempt}.json'
        atomic_json(receipt,dict(status='started',at_utc=stamp(),pending_tasks=len(tasks),pid=os.getpid()))
        teacher=None
        if tasks:
            idle=idle_sampler(cfg)
            if not idle['passed']:
                atomic_json(receipt,dict(status='waiting_for_idle',at_utc=stamp(),idle=idle,model_loaded=False))
                raise RuntimeError('Frozen neural timing idle-load threshold exceeded before model load')
            try:
                teacher,profile=teacher_loader()
            except Exception:
                atomic_json(receipt,dict(status='model_load_failed',at_utc=stamp(),error=traceback.format_exc()))
                raise
            atomic_json(out/'services'/f'{attempt}.json',dict(status='resident',at_utc=stamp(),profile=profile,
                model_loads_in_service=1,route_clocks_exclude_load_and_synthetic_warmup=True))
        for target,request in tasks:
            if time.perf_counter()-started > extra['service_timeout_seconds']:
                atomic_json(receipt,dict(status='service_limit_reached',at_utc=stamp(),completed_tasks=len(results)))
                raise TimeoutError('Neural timing service limit reached at a persisted task boundary')
            idle=idle_sampler(cfg)
            if not idle['passed']:
                atomic_json(receipt,dict(status='waiting_for_idle',at_utc=stamp(),idle=idle,next_task=target.name))
                raise RuntimeError('Frozen neural timing idle-load threshold exceeded; completed tasks retained')
            marker=target.with_suffix('.started.json')
            prior=read(marker) if marker.exists() else None
            atomic_json(marker,dict(attempt=attempt,at_utc=stamp(),request_sha256=signature(request),
                                    previous_interrupted_attempt=prior,idle_before=idle))
            try:
                result=task_runner(request['item'],teacher,cfg)
                verify_task(result,request,require_affinity)
            except Exception:
                atomic_json(receipt,dict(status='failed',at_utc=stamp(),task=target.name,error=traceback.format_exc(),
                                        completed_tasks=len(results)))
                raise
            atomic_json(target,dict(status='completed',at_utc=stamp(),attempt=attempt,idle_before=idle,
                                    request_sha256=signature(request),result_sha256=signature(result),result=result))
            results.append((target,result))
            print(json.dumps(dict(task=target.name,status='saved')),flush=True)
        rows=[r for _,result in results for t in result['trajectories'] for r in t['records']]
        completion=dict(status='completed',at_utc=stamp(),identity=identity,original_instances=len(items),
            method='neural_direct',records=len(rows),solver_seeds=cfg['solver_seeds'],deadline_seconds=cfg['deadline_seconds'],
            failed_records=sum(r['solver_failed'] for r in rows),
            unavailable_deadline_records=sum(r['status']=='unavailable' for r in rows),
            tasks_sha256={p.relative_to(out).as_posix():digest(p) for p,_ in sorted(results)},
            services_sha256={p.relative_to(out).as_posix():digest(p) for p in sorted((out/'services').glob('*.json'))},
            max_atomic_overrun_seconds=max(r['atomic_overrun_seconds'] for r in rows),
            current_attempt_wall_seconds=time.perf_counter()-started,
            model_residency='one_ensemble_per_serial_service',gpu_resource_is_additional=True,
            no_method_selection_from_final=True,shared_host_interference_cannot_be_ruled_out=True,
            incomplete_attempt_costs='Started receipts retained; interrupted services have unknown unrecorded CPU/GPU cost')
        if teacher is not None and hasattr(teacher,'torch'):
            completion['current_service_gpu_memory']=dict(
                cuda_peak_allocated_bytes=int(teacher.torch.cuda.max_memory_allocated()),
                cuda_peak_reserved_bytes=int(teacher.torch.cuda.max_memory_reserved()),
                process=process_memory())
        if post_run_verifier:
            post_run_verifier()
        atomic_json(out/'completed.json',completion)
        atomic_json(receipt,dict(status='completed',at_utc=stamp(),evaluated_tasks=len(tasks),
                                wall_seconds=time.perf_counter()-started))
        return completion


def evaluate(prepared,primary_path,supplement_path,manifest_path,output,model_source):
    primary,supplement=read(primary_path),read(supplement_path)
    primary_sha,supplement_sha=digest(primary_path),digest(supplement_path)
    verify_neural_timing(supplement,primary,primary_sha,model_source)
    require(digest(manifest_path)==supplement['manifest_sha256'],'Neural timing manifest changed')
    with Path(manifest_path).open(encoding='utf-8',newline='') as stream:
        selection=select_timing_identities(list(csv.DictReader(stream)))
    require(selection==supplement['timing_selection'],'Neural timing frozen identities changed')
    proof=read(Path(prepared)/'completed.json');data=Path(prepared)/'instances.jsonl'
    require(proof['status']=='completed' and proof['freeze_sha256']==digest(primary_path) and
            proof['data_sha256']==digest(data),'Neural timing prepared-data freeze mismatch')
    wanted={r['instance_id'] for r in selection['identities']}
    with data.open(encoding='utf-8') as stream:
        items=[row for row in map(json.loads,stream) if row['instance_id'] in wanted]
    require(len(items)==len({r['instance_id'] for r in items})==138,'Neural timing input coverage mismatch')
    data_sha,manifest_sha=proof['data_sha256'],supplement['manifest_sha256']
    identity=dict(primary_freeze_sha256=primary_sha,timing_freeze_sha256=supplement_sha,
                  prepared_data_sha256=data_sha,manifest_sha256=manifest_sha)
    def reverify():
        require(digest(primary_path)==primary_sha,'Neural timing primary freeze changed during evaluation')
        require(digest(supplement_path)==supplement_sha,'Neural timing supplement changed during evaluation')
        require(digest(data)==data_sha,'Neural timing prepared data changed during evaluation')
        require(digest(manifest_path)==manifest_sha,'Neural timing manifest changed during evaluation')
        verify_neural_timing(supplement,primary,primary_sha,model_source)
    with pinned_cpu(supplement['protocol']['cpu_index']):
        result=evaluate_items(items,primary,supplement,output,identity,model_source,post_run_verifier=reverify)
    reverify()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','freeze','timing-freeze','manifest','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    sources=parser.add_mutually_exclusive_group(required=True)
    for name in ('archive','weights-root','legacy-root'):
        sources.add_argument('--'+name,type=Path)
    args=parser.parse_args()
    model_source={k:getattr(args,k) for k in ('archive','weights_root','legacy_root') if getattr(args,k) is not None}
    result=evaluate(args.prepared,args.freeze,args.timing_freeze,args.manifest,args.output,model_source)
    print(json.dumps(dict(status=result['status'],records=result['records'],failed_records=result['failed_records'])))


if __name__=='__main__':
    main()
