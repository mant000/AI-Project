"""Rebuild prepared inputs and both deterministic audits from anonymous code.

Run only AFTER the original frozen pipeline and both audits passed. Never calls
an evaluator, changes a rule, trains, or regenerates a final search trajectory.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys
import tarfile
import time
import traceback

FREEZE='f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'
TIMING='6e2c8b1c5b11bb46ef99808e13541e8cb5be8caf1aeb172cd1a35600bd3fda46'
DATA='7fd3712e365c03d504e342d4139bf94780d97d20aa55652dbe54ec9eb66b6e32'
def read(p):return json.loads(Path(p).read_text('utf-8'))
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8',newline='\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def need(c,m):
    if not c:raise ValueError(m)


def gate(primary,supplement,collector,pipeline_exit):
    need(pipeline_exit.strip()=='0' and collector.get('scientific_evaluation_acceptance') is True and
         collector.get('status')=='both_scientific_audits_passed_and_remaining_outputs_backed_up','Original pipeline incomplete')
    need(primary.get('status')==supplement.get('status')=='passed' and primary['analyzed_routes']==137310,'Both original audits required')
    need(primary['no_methods_selected_from_final'] and supplement['no_methods_selected_from_final'] and
         supplement['scope']=='all_four_declared_supplements_only' and
         set(supplement['audited_components'])=={'references','neural_fixed_work','cpu_timing','neural_timing'},'Full no-selection supplement gate required')


def same_science(original,rebuilt):
    """Only the two declared run-metadata fields may differ."""
    def stripped(value):return {k:v for k,v in value.items() if k not in ('at_utc','analysis_wall_seconds')}
    need(stripped(original)==stripped(rebuilt),'Fresh analysis changed a scientific/cost/coverage field')


def run(a):
    primary=a.expanded/'exact_and_primary';full=a.expanded/'cpu_timing_full_audits_figures'
    gate(read(primary/'final-analysis/verification.json'),read(full/'final-supplement-analysis/verification.json'),
         read(a.collector),(full/'final-pipeline.exit').read_text())
    public=read(a.source_proof)
    need(public.get('status')=='passed_anonymous_archive_matches_all_raw_git_blobs' and
         public['all_committed_file_bytes_match'] and public['anonymous_HTTP_download_performed_this_run'], 'Actual anonymous source acquisition required')
    need(sha(a.source_archive)==public['archive_sha256'],'Anonymous code archive changed')
    need(not a.work.exists(),'Use a new reproduction directory')
    if hasattr(os,'statvfs'):
        available=os.statvfs(a.work.parent)
        need(available.f_favail>public['files']+8000 and available.f_bavail*available.f_frsize>1024**3,
             'Insufficient own-workspace inode/storage reserve; do not duplicate raw archives')
    a.work.mkdir(parents=True);code=a.work/'code';code.mkdir()
    begin,cpu=time.perf_counter(),time.process_time()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{a.cpu});os.nice(19)
    seen=set()
    with tarfile.open(a.source_archive) as tar:
        for item in tar:
            if item.isdir():continue
            name=PurePosixPath('/'.join(item.name.split('/')[1:]))
            need(item.isfile() and not name.is_absolute() and '..' not in name.parts and '\\' not in str(name) and str(name) not in seen,'Unsafe source archive')
            path=code/Path(*name.parts);path.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(item) as source,path.open('xb') as target:
                for b in iter(lambda:source.read(8*1024**2),b''):target.write(b)
            path.chmod(item.mode & 0o777);seen.add(str(name))
    need(len(seen)==public['files'],'Source file inventory changed')
    assets=read(code/'reproduction/final-publication-v1/result_assets.json');asset_proof=read(a.asset_proof)
    need(asset_proof['status']=='passed_anonymous_archive_matches_all_raw_git_blobs' and
         asset_proof['commit']==assets['asset_commit'] and asset_proof['all_committed_file_bytes_match'],
         'Published result asset identity changed')
    freeze=primary/'final-freeze-v1/protocol_frozen.json';timing=primary/'final-freeze-v1/timing_frozen.json'
    need(sha(freeze)==FREEZE and sha(timing)==TIMING,'Freeze changed')
    for name,expected in read(freeze)['files_sha256'].items():need(sha(code/name)==expected,'Frozen scientific source changed: '+name)
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    steps=[]
    def step(name,args):
        before=time.perf_counter();record=dict(stage=name,argv=[str(x) for x in args],at_utc=datetime.now(timezone.utc).isoformat())
        save(a.work/(name+'.started.json'),record)
        with (a.work/(name+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run([str(x) for x in args],cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        record.update(exit_code=result.returncode,wall_seconds=time.perf_counter()-before,log_sha256=sha(a.work/(name+'.log')))
        save(a.work/(name+'.json'),record);steps.append(record)
        print(json.dumps(dict(stage=name,exit_code=result.returncode)),flush=True)
        need(result.returncode==0,'Reproduction step failed: '+name)
    py=sys.executable
    try:
        step('tests77',[py,'-B','-m','unittest','discover','-s','tests','-v'])
        step('prepare',[py,'-B','scripts/prepare_final_inputs.py','--root',a.runtime,'--manifest',code/'configs/final_reserved_manifest.csv',
                        '--freeze',freeze,'--output',a.work/'prepared'])
        need(read(a.work/'prepared/completed.json')['data_sha256']==DATA,'Fresh final panel identity changed')
        step('primary',[py,'-B','scripts/analyze_final.py','--prepared',a.work/'prepared','--study',primary/'final-exact',
                        '--freeze',freeze,'--output',a.work/'primary'])
        step('supplements',[py,'-B','scripts/analyze_final_supplements.py','--prepared',a.work/'prepared','--freeze',freeze,
            '--timing-freeze',timing,'--references',a.expanded/'references/final-references',
            '--neural-fixed-work',a.expanded/'neural_fixed/final-neural','--cpu-timing',full/'final-timing',
            '--neural-timing',a.expanded/'neural_timing/final-neural-timing','--output',a.work/'supplements'])
        for old,new in [(primary/'final-analysis',a.work/'primary'),(full/'final-supplement-analysis',a.work/'supplements')]:
            oldproof,newproof=read(old/'verification.json'),read(new/'verification.json')
            need(newproof['status']=='passed','Fresh audit did not pass')
            for folder,proof in [(old,oldproof),(new,newproof)]:
                for name,expected in proof['output_sha256'].items():need(sha(folder/name)==expected,'Audited output changed')
            for name in ('instance_means.json','route_metrics.jsonl'):need(sha(old/name)==sha(new/name),'Scientific record bytes differ: '+name)
            same_science(read(old/'summary.json'),read(new/'summary.json'))
        step('plots',[py,'-B','scripts/plot_final_results.py','--screening',code/'results/common-pool-screening-v1/summary.json',
                      '--final-analysis',a.work/'primary','--output',a.work/'figures'])
        result=dict(status='passed_fresh_anonymous_code_prepare_both_analyses_and_plots',source_commit=public['commit'],
            source_archive_sha256=sha(a.source_archive),source_proof_sha256=sha(a.source_proof),
            result_asset_commit=assets['asset_commit'],result_asset_public_proof_sha256=sha(a.asset_proof),
            result_input_scope='Hash-bound published saved results may be reused from cached originals via read-only path aliases; anonymous result archive was independently byte-verified',
            prepared_data_sha256=DATA,primary_routes=137310,supplement_routes=57000,
            scientific_and_cost_fields_equal_except_declared_run_metadata=True,all_instance_means_and_route_metric_bytes_equal=True,
            new_solver_trajectory_or_training_executed=False,official_source_bytes_reused_from_prior_verified_fresh_acquisition=True,
            environment='Existing isolated CPU venv, new source and output directories, same physical host/kernel; no new dependency installation',
            CPU_affinity=[a.cpu],wall_seconds=time.perf_counter()-begin,process_CPU_seconds=time.process_time()-cpu,
            child_CPU_not_measured_by_process_CPU=True,steps=steps,final_delivery_complete=False,helper_sha256=sha(__file__))
        save(a.work/'completed.json',result);return result
    except BaseException:
        save(a.work/'failed.json',dict(status='fresh_analysis_verification_failed_no_solver_retry',traceback=traceback.format_exc(),
            wall_seconds=time.perf_counter()-begin,process_CPU_seconds=time.process_time()-cpu,steps=steps,final_delivery_complete=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('expanded','collector','source-archive','source-proof','asset-proof','runtime','work'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cpu',type=int,default=111);a=p.parse_args()
    for name in ('expanded','collector','source_archive','source_proof','asset_proof','runtime','work'):setattr(a,name,getattr(a,name).resolve())
    print(json.dumps(run(a)))
