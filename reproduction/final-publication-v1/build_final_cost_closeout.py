"""Link every completed experimental cost scope, retaining unmeasured activity.

Scopes overlap: this ledger deliberately provides no additive project/GPU total.
The original30 historical scopes and completed-delivery ledger remain unchanged.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from export_full_final_values import read, save, sha, need


def observed(value):
    """A zero sum with NO measurements is unknown; measured zero stays zero."""
    if isinstance(value, list):return [observed(v) for v in value]
    if not isinstance(value, dict):return value
    out={k:observed(v) for k,v in value.items()}
    count=value.get('observed_count',value.get('known_observations'))
    if 'known_sum' in value and count==0:out['known_sum']=None
    return out


def coordinator_history(root):
    records=[];sources={}
    for folder in ('pipeline-resume-v1','pipeline-resume-v2'):
        for path in sorted((root/folder).glob('*.json')):
            row=read(path)
            if path.name.endswith('-raw.json'):continue  # Same invocation's classified receipt is authoritative.
            if all(k in row for k in ('stage','attempt_index','wall_seconds','exit_code')):
                records.append(dict(relative_path=path.relative_to(root).as_posix(),**row))
                sources[path.relative_to(root).as_posix()]=sha(path)
    stages={}
    for stage in sorted({r['stage'] for r in records}):
        rows=[r for r in records if r['stage']==stage]
        need(all(math.isfinite(r['wall_seconds']) and r['wall_seconds']>=0 for r in rows),'Invalid invocation clock')
        stages[stage]=dict(invocations=len(rows),measured_invocation_wall_seconds=math.fsum(r['wall_seconds'] for r in rows),
            successful_invocations=sum(r['exit_code']==0 for r in rows),
            pre_task_idle_invocations=sum(r['exit_code']!=0 and r.get('idle_only_resume_permitted') is True for r in rows),
            other_nonzero_invocations=sum(r['exit_code']!=0 and r.get('idle_only_resume_permitted') is not True for r in rows),
            measured_invocation_wall_is_enclosing_scope_not_extra_search_cost=True)
        if stage=='cpu-timing':
            starts=[datetime.fromisoformat(r['at_utc'])-timedelta(seconds=r['wall_seconds']) for r in rows]
            ends=[datetime.fromisoformat(r['at_utc']) for r in rows]
            stages[stage]['elapsed_span_including_gaps_seconds']=(max(ends)-min(starts)).total_seconds()
    unknown=[]
    for folder in ('pipeline-resume-v1','pipeline-resume-v2'):
        p=root/folder/'failed.json'
        if p.exists():
            unknown.append(dict(receipt=p.relative_to(root).as_posix(),sha256=sha(p),
                invocation_or_outage_CPU_seconds=None,invocation_GPU_seconds=None,
                note='Retained infrastructure failure; no missing clock inferred from outage duration.'))
    return dict(stage_summaries=stages,invocations=records,source_sha256=sources,unmeasured_failure_scopes=unknown)


def build(values_dir,supplement_root,collector_path,backup_path,output,activities):
    values_dir,supplement_root,output=map(Path,(values_dir,supplement_root,output))
    proof=read(values_dir/'verification.json')
    need(proof['status']=='passed_export_only_not_delivery' and proof['both_original_full_analyses_required'], 'Full audits required')
    for name,expected in proof['output_sha256'].items():need(sha(values_dir/name)==expected,'Export changed')
    values,costs=read(values_dir/'full_values.json'),read(values_dir/'full_cost_evidence.json')
    need(values['scientific_evaluation_accepted'] and values['selection_from_final'] is False,'Final method selection refused')
    cpu=read(supplement_root/'final-timing/completed.json')
    need(cpu['status']=='completed' and cpu['records']==31740 and len(cpu['tasks_sha256'])==3174,'CPU incomplete')
    cpu_audit=next(r for r in values['audits'] if r['component']=='cpu_timing')
    need(sha(supplement_root/'final-timing/completed.json')==cpu_audit['completion_sha256'],'CPU completion changed')
    collector,backup=read(collector_path),read(backup_path)
    need(collector['status']=='both_scientific_audits_passed_and_remaining_outputs_backed_up' and
         collector['scientific_evaluation_acceptance'] and collector['backup_receipt']==backup,'Collector gate not passed')
    here=Path(__file__).resolve().parent
    historical,delivery=read(here/'cost_ledger.json'),read(here/'delivery_cost_ledger.json')
    pv,dv=read(here/'cost_ledger_verification.json'),read(here/'delivery_cost_verification.json')
    need(len(historical['stages'])==30 and sha(here/'cost_ledger.json')==delivery['historical_ledger_sha256'], 'Historical ledger changed')
    need(sha(here/'cost_ledger.json')==pv['ledger_sha256'],'Historical verification changed')
    need(sha(here/'delivery_cost_ledger.json')==dv['ledger_sha256'],'Completed delivery ledger changed')
    source_paths={'full_export_proof':values_dir/'verification.json','full_cost_evidence':values_dir/'full_cost_evidence.json',
        'CPU_completion':supplement_root/'final-timing/completed.json','collector_completion':Path(collector_path),
        'full_backup_receipt':Path(backup_path),'historical_ledger':here/'cost_ledger.json','historical_verification':here/'cost_ledger_verification.json',
        'completed_delivery_ledger':here/'delivery_cost_ledger.json','completed_delivery_verification':here/'delivery_cost_verification.json'}
    activity=[]
    for i,path in enumerate(activities):
        path=Path(path);source_paths['additional_activity_'+str(i)]=path
        activity.append(dict(name=path.name,receipt=read(path),sha256=sha(path),scope='Retain original clock names/scopes; no blind sum.'))
    summaries={}
    for component,evidence in costs.items():
        keys=('trajectory_cost_totals','task_cost_totals','route_service_totals','known_chunk_wall_seconds',
              'model_load_measurements','unknown_hard_worker_costs','unknown_interrupted_attempts',
              'incomplete_coordinator_receipts','trajectory_cost_counted_once_for_both_deadlines',
              'loading_is_separate_from_route_service','gpu_assistance_is_additional_resource')
        summaries[component]=observed({k:evidence[k] for k in keys if k in evidence})
    need(len(costs['cpu_timing']['trajectory_measurements'])==15870 and
         len(costs['neural_timing']['trajectory_measurements'])==690,'Do not double-count deadline views')
    result=dict(status='all_recorded_experiment_cost_scopes_linked_unmeasured_costs_explicit',
        at_utc=datetime.now(timezone.utc).isoformat(),scientific_evaluation_accepted=True,final_delivery_complete=False,
        project_total_claimed=False,gpu_active_hours_measured=False,
        historical_ledger=dict(sha256=sha(here/'cost_ledger.json'),scopes=30,original_ledger=historical),
        completed_delivery_ledger=dict(sha256=sha(here/'delivery_cost_ledger.json'),scopes=len(delivery['stages']),original_ledger=delivery),
        full_evaluation_cost_summaries=summaries,
        full_evaluation_raw_cost_evidence=dict(relative_report_bundle_path='report_authoring/final/inputs/full-supplements-v1/full_cost_evidence.json',
            sha256=sha(values_dir/'full_cost_evidence.json'),includes_all_raw_cost_receipts=True),
        CPU_coordinator_history=coordinator_history(supplement_root),
        full_backup=dict(receipt=backup,scope='Remote snapshot creation+hash verification; no solver work'),
        completion_collector=dict(receipt=collector,scope='Outer elapsed includes waiting; process CPU separate, not GPU-active time'),
        additional_activity=activity,
        unmeasured_activity=[dict(scope=s,wall_seconds=None,CPU_seconds=None,GPU_active_seconds=None) for s in
            ['Guardian-v1 interrupted invocation and original partial neural invocation clocks not fully recorded',
             'Earlier failed downloads/uploads without measured clocks; retained receipts remain authoritative',
             'Interactive authoring, Word/visual review, unmetered failed layout iterations',
             'Unmetered transfers/local verification and final publication; later measured receipts form a separate addendum']],
        rules=['Full component scopes overlap the earlier partial ledgers; they are replacements/refinements of evidence, never extra solver runs.',
               'Count each physical trajectory once across1/5s; logical aliases/selection duplicates share physical costs.',
               'Search, task/subprocess, service, loading and coordinator clocks are nested/nonadditive.',
               'No measurements means null, never zero; measured zero remains zero. Failed work is retained.',
               'Final report/release clocks recorded after code freeze belong to a separate immutable activity addendum.'],
        sources={k:dict(bytes=p.stat().st_size,sha256=sha(p)) for k,p in source_paths.items()})
    need(not output.exists(),'Preserve old ledger versions');save(output,result)
    verify=dict(status='passed_all_recorded_cost_scopes_linked_not_project_total',ledger_sha256=sha(output),
        source_files_verified=len(source_paths),historical_scopes=30,completed_delivery_scopes=len(delivery['stages']),
        CPU_physical_trajectories=15870,neural_physical_trajectories=690,project_total_claimed=False,final_delivery_complete=False)
    save(output.with_name(output.stem+'-verification.json'),verify)
    return verify


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('values-directory','supplement-root','collector','backup-receipt','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--activity',type=Path,action='append',default=[])
    a=p.parse_args();print(json.dumps(build(a.values_directory,a.supplement_root,a.collector,a.backup_receipt,a.output,a.activity)))
