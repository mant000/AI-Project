"""Continue deterministic audits with resolved cached-input paths; no solver."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

BASE=Path('/autodl-fs/data/tsp-state-value/final-20261202')
OLD=BASE/'fresh-final-code-analysis-v1';OUT=BASE/'fresh-final-code-analysis-resolved-v2'
PUBLIC=BASE/'final-closeout-public-v1'
sys.path.insert(0,str(PUBLIC))
from run_fresh_final_analysis_v1 import read,save,sha,need,same_science,gate,FREEZE,TIMING,DATA

def run():
    failure=read(OLD/'failed.json');log=(OLD/'primary.log').read_text()
    need(failure['steps'][-1]['stage']=='primary' and failure['steps'][-1]['exit_code']==1 and
         'is not in the subpath' in log and 'relative_to(study)' in log,'Only identified path-alias failure permitted')
    need(read(OLD/'tests77.json')['exit_code']==read(OLD/'prepare.json')['exit_code']==0,'Original fresh tests/prepare must pass')
    need(read(OLD/'prepared/completed.json')['data_sha256']==DATA,'Fresh panel changed')
    gate(read(BASE/'final-analysis/verification.json'),read(BASE/'final-supplement-analysis/verification.json'),
         read(BASE/'final-output-collector-v1/completed.json'),(BASE/'final-pipeline.exit').read_text())
    source=read(PUBLIC/'public-final-code-C-v1.json');asset=read(PUBLIC/'public-final-assets-A-v1.json')
    code=OLD/'code';freeze=BASE/'final-freeze-v1/protocol_frozen.json';timing=BASE/'final-freeze-v1/timing_frozen.json'
    need(sha(freeze)==FREEZE and sha(timing)==TIMING,'Freeze bytes changed')
    need(source['anonymous_HTTP_download_performed_this_run'] and source['all_committed_file_bytes_match'] and
         sha(PUBLIC/'public-final-code-C-v1.tar.gz')==source['archive_sha256'],'Anonymous code archive changed')
    need(read(code/'reproduction/final-publication-v1/result_assets.json')['asset_commit']==asset['commit'],'Asset identity changed')
    for name,h in read(freeze)['files_sha256'].items():need(sha(code/name)==h,'Frozen code changed')
    need(not OUT.exists(),'Preserve earlier continuation');OUT.mkdir()
    os.sched_setaffinity(0,{111});os.nice(19)
    begin,cpu=time.perf_counter(),time.process_time();steps=[]
    env=os.environ.copy();env.pop('PYTHONPATH',None)
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    def step(name,args):
        t=time.perf_counter();row=dict(stage=name,argv=[str(x) for x in args],at_utc=datetime.now(timezone.utc).isoformat())
        save(OUT/(name+'.started.json'),row)
        with (OUT/(name+'.log')).open('w') as f:r=subprocess.run([str(x) for x in args],cwd=code,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
        row.update(exit_code=r.returncode,wall_seconds=time.perf_counter()-t,log_sha256=sha(OUT/(name+'.log')))
        save(OUT/(name+'.json'),row);steps.append(row);print(json.dumps(row),flush=True)
        need(r.returncode==0,'Deterministic audit failed: '+name)
    try:
        step('primary',[sys.executable,'-B',code/'scripts/analyze_final.py','--prepared',OLD/'prepared',
            '--study',(BASE/'final-exact').resolve(),'--freeze',freeze.resolve(),'--output',OUT/'primary'])
        step('supplements',[sys.executable,'-B',code/'scripts/analyze_final_supplements.py','--prepared',OLD/'prepared',
            '--freeze',freeze.resolve(),'--timing-freeze',timing.resolve(),'--references',(BASE/'final-references').resolve(),
            '--neural-fixed-work',(BASE/'final-neural').resolve(),'--cpu-timing',(BASE/'final-timing').resolve(),
            '--neural-timing',(BASE/'final-neural-timing').resolve(),'--output',OUT/'supplements'])
        for old,new in [(BASE/'final-analysis',OUT/'primary'),(BASE/'final-supplement-analysis',OUT/'supplements')]:
            for folder in [old,new]:
                p=read(folder/'verification.json');need(p['status']=='passed','Audit did not pass')
                for name,h in p['output_sha256'].items():need(sha(folder/name)==h,'Audited output changed')
            for name in ['instance_means.json','route_metrics.jsonl']:need(sha(old/name)==sha(new/name),'Scientific bytes changed')
            same_science(read(old/'summary.json'),read(new/'summary.json'))
        step('plots',[sys.executable,'-B',code/'scripts/plot_final_results.py','--screening',code/'results/common-pool-screening-v1/summary.json',
            '--final-analysis',OUT/'primary','--output',OUT/'figures'])
        result=dict(status='passed_fresh_anonymous_code_prepare_both_analyses_and_plots',source_commit=source['commit'],
            result_asset_commit=asset['commit'],source_archive_sha256=source['archive_sha256'],prepared_data_sha256=DATA,
            source_proof_sha256=sha(PUBLIC/'public-final-code-C-v1.json'),result_asset_public_proof_sha256=sha(PUBLIC/'public-final-assets-A-v1.json'),
            primary_routes=137310,supplement_routes=57000,scientific_and_cost_fields_equal_except_declared_run_metadata=True,
            all_instance_means_and_route_metric_bytes_equal=True,new_solver_trajectory_or_training_executed=False,
            infrastructure_recovery='Resolved input paths passed to unchanged frozen CLI; retained v1 alias relative_to failure; no algorithm/arithmetic/seed changes.',
            prior_failure_sha256=sha(OLD/'failed.json'),prior_primary_log_sha256=sha(OLD/'primary.log'),
            prior_fresh_tests_receipt=read(OLD/'tests77.json'),prior_fresh_prepare_receipt=read(OLD/'prepare.json'),
            source_directory=str(code),output_directory=str(OUT),
            environment='Same host, existing isolated CPU venv, anonymously acquired new C source and new outputs. Cached hash-bound official/result input bytes; no new source acquisition claimed.',
            CPU_affinity=[111],wall_seconds=time.perf_counter()-begin,process_CPU_seconds=time.process_time()-cpu,
            child_CPU_not_measured_by_process_CPU=True,steps=steps,helper_sha256=sha(__file__),final_delivery_complete=False)
        save(OUT/'completed.json',result);return result
    except BaseException:
        save(OUT/'failed.json',dict(status='resolved_input_analysis_failed',traceback=traceback.format_exc(),steps=steps,
            wall_seconds=time.perf_counter()-begin,process_CPU_seconds=time.process_time()-cpu));raise

if __name__=='__main__':print(json.dumps(run()))
