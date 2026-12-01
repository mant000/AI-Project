"""Synthetic-only timing boundaries, objective semantics, freeze and recovery."""
import copy
import itertools
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'scripts'))
import evaluate_final_timing as timing
from evaluate_final import collect_methods, matrix_state, independently_reprice
from prepare_final_inputs import atomic_json,digest,signature
from test_final_inputs import frozen_fixture,synthetic_item


def supplement_fixture(primary):
    identities=[]
    for group in timing.SELECTION_GROUPS:
        source,label=group.split('/')
        for i in range(16):
            identities.append(dict(instance_id=f'{group}:{i:02d}',source=source,
                nodes=int(label) if source=='joshi' else 100,group=group,
                source_file=f'data/tsp/tsp{label}_test_concorde.txt' if source=='joshi' else
                f'data/data_farm/tsp/tsp100/tsp100_{label}.txt'))
    identities.extend(dict(instance_id=f'tsplib:{i}',source='tsplib',nodes=80,group='tsplib',
                           source_file=f'fixture{i}.tsp.gz') for i in range(42))
    return dict(status='frozen',primary_freeze_sha256='a'*64,manifest_sha256=primary['manifest_sha256'],
        method_changes_after_final_prohibited=True,final_reference_costs_or_solver_results_read_before_freeze=False,
        files_sha256={p:digest(CODE/p) for p in timing.TIMING_SOURCES},
        timing_selection=dict(kind='stratified_fixed',seed=9187,per_joshi_or_invit_group=16,
                              all_tsplib=True,identities=identities),
        protocol=dict(instances=138,deadline_seconds=[1.,5.],solver_seeds=[0,1,2,3,4],threads=1,workers=1,
                      cpu_index=0,schedule_seed=9081,atomic_operation='full_sweep_including_penalty_and_snapshot',
                      initialization_and_compilation_included=True,
                      failure_policy='record_and_keep_last_completed_snapshot',external_baselines=[],
                      hard_worker_failure_policy='record_all_seed_deadlines_unavailable_no_retry',
                      idle_sample_seconds=.25,max_cpu_busy_fraction=.2,max_host_busy_fraction=.2,
                      worker_wall_timeout_seconds=60,worker_cpu_limit_seconds=40,worker_address_space_gib=2))


def synthetic_prepared_timing(root, primary, supplement):
    """138 tiny synthetic inputs for orchestration/hash tests, never real final."""
    items=[synthetic_item(i) for i in range(138)]
    supplement['timing_selection']=dict(identities=[dict(instance_id=i['instance_id']) for i in items])
    manifest=root/'manifest.csv';manifest.write_text('instance_id\nsynthetic-only\n',encoding='utf-8')
    supplement['manifest_sha256']=digest(manifest)
    primary_path=root/'primary.json';atomic_json(primary_path,primary)
    supplement['primary_freeze_sha256']=digest(primary_path)
    supplement_path=root/'supplement.json';atomic_json(supplement_path,supplement)
    prepared=root/'prepared';prepared.mkdir()
    data=prepared/'instances.jsonl'
    data.write_text(''.join(json.dumps(item)+'\n' for item in items),encoding='utf-8')
    atomic_json(prepared/'completed.json',dict(status='completed',freeze_sha256=digest(primary_path),data_sha256=digest(data)))
    return dict(primary=primary_path,supplement=supplement_path,manifest=manifest,data=data,prepared=prepared)


class TimingContracts(unittest.TestCase):
    def test_production_reverification_reads_disk_bindings_after_work(self):
        for changed_name in ('primary','supplement','manifest','data'):
            with self.subTest(changed=changed_name),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);primary=frozen_fixture();supplement=supplement_fixture(primary)
                paths=synthetic_prepared_timing(root,primary,supplement)
                def changed_during_work(*args,**kwargs):
                    path=paths[changed_name]
                    path.write_text(path.read_text(encoding='utf-8')+' ',encoding='utf-8')
                    kwargs['post_run_verifier']()
                    self.fail('Disk mutation must prevent completion')
                with patch.object(timing,'verify_timing_freeze',return_value=supplement['protocol']),\
                     patch.object(timing,'select_timing_identities',return_value=supplement['timing_selection']),\
                     patch.object(timing.os,'sched_getaffinity',return_value={0},create=True),\
                     patch.object(timing,'evaluate_items',side_effect=changed_during_work),\
                     self.assertRaisesRegex(ValueError,'changed during evaluation'):
                    timing.evaluate(paths['prepared'],paths['primary'],paths['supplement'],paths['manifest'],root/'out')

    def test_worker_timeout_records_all_deadlines_unknown_cost_and_complete_receipt(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        request=dict(config=supplement['protocol'],item=synthetic_item(),method=collect_methods(primary)[0])
        failure=subprocess.TimeoutExpired(['synthetic'],60,output=b'partial stdout',stderr=b'limited worker')
        with patch.object(timing.subprocess,'run',side_effect=failure):
            result=timing.execute_task(request)
        timing.verify_task(result,request)
        self.assertEqual(len(result['trajectories']),5)
        self.assertGreaterEqual(result['subprocess_wall_seconds'],0)
        receipt=result['worker_receipt']
        self.assertEqual(receipt['command'][-1],'--worker')
        self.assertEqual(receipt['request_sha256'],signature(request))
        self.assertEqual(receipt['stdout'],'partial stdout')
        self.assertEqual(receipt['stderr'],'limited worker')
        self.assertTrue(receipt['timed_out'])
        self.assertIsNone(receipt['consumed_cpu_seconds'])
        for trajectory in result['trajectories']:
            self.assertIsNone(trajectory['search_cpu_seconds'])
            self.assertIsNone(trajectory['search_wall_seconds'])
            for row in trajectory['records']:
                self.assertTrue(row['solver_failed'])
                self.assertEqual(row['status'],'unavailable')
                for field in ('best_tour','original_length','gap_percent','completed_seconds','atomic_overrun_seconds'):
                    self.assertIsNone(row[field])

    def test_worker_resource_exit_is_terminal_and_completed_reuse_never_retries(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        idle=lambda cfg:dict(passed=True,synthetic_fixture=True)
        exited=subprocess.CompletedProcess(['synthetic'],returncode=-9,stdout='',stderr='synthetic OOM')
        with tempfile.TemporaryDirectory() as directory,patch.object(timing.subprocess,'run',return_value=exited) as process:
            result=timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},idle_sampler=idle)
            self.assertEqual(process.call_count,4)
            self.assertEqual(result['hard_worker_failed_tasks'],4)
            self.assertEqual(result['failed_records'],40)
            self.assertEqual(result['unavailable_deadline_records'],40)
            self.assertIsNone(result['max_atomic_overrun_seconds'])
            def forbidden(*_):
                self.fail('Terminal hard failure must never be retried')
            again=timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                task_runner=forbidden,idle_sampler=forbidden)
            self.assertEqual(signature(result),signature(again))

    def test_operator_interrupt_is_not_a_terminal_worker_failure(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        request=dict(config=supplement['protocol'],item=synthetic_item(),method=collect_methods(primary)[0])
        with patch.object(timing.subprocess,'run',side_effect=KeyboardInterrupt),self.assertRaises(KeyboardInterrupt):
            timing.execute_task(request)

    def test_final_reverification_prevents_completion_and_retains_tasks(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        idle=lambda cfg:dict(passed=True)
        def failed_worker(request):
            return timing.hard_worker_failure(request,dict(error='synthetic resource kill',
                consumed_cpu_seconds=None,observed_wall_seconds=.1))
        def changed():
            raise ValueError('prepared data changed during evaluation')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'prepared data changed'):
                timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                    task_runner=failed_worker,idle_sampler=idle,post_run_verifier=changed)
            self.assertFalse((Path(directory)/'completed.json').exists())
            self.assertEqual(len(list((Path(directory)/'tasks').glob('*.json'))),8)
            def forbidden(*_):
                self.fail('Persisted tasks must survive end-of-run validation failure')
            checks=[]
            timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                task_runner=forbidden,idle_sampler=forbidden,post_run_verifier=lambda:checks.append(1))
            self.assertEqual(checks,[1])
            with self.assertRaisesRegex(ValueError,'prepared data changed'):
                timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                    task_runner=forbidden,idle_sampler=forbidden,post_run_verifier=changed)

    def test_identity_selection_is_fixed_balanced_and_outcome_free(self):
        manifest=[]
        def add(source,n,file,line):
            index=len(manifest)
            manifest.append(dict(instance_id=f'{source}:{file}:{line}',source=source,nodes=n,
                source_file=file,source_line=line,project_use='final_fixture',
                coordinate_set_sha256=f'exact-{index}',coordinate_float32_sha256=f'f32-{index}',
                distance_convention='tsplib_euc_2d' if source=='tsplib' else 'continuous_euclidean'))
        for n in (50,100,200):
            for line in range(1,257):
                add('joshi',n,f'data/tsp/tsp{n}_test_concorde.txt',line)
        for group in ('clustered1','explosion','implosion'):
            for line in range(1,129):
                add('invit',100,f'data/data_farm/tsp/tsp100/tsp100_{group}.txt',line)
        for i in range(42):
            add('tsplib',80,f'fixture{i}.tsp.gz',0)
        selected=timing.select_timing_identities(manifest)
        again=timing.select_timing_identities(list(reversed(manifest)))
        self.assertEqual(selected,again)
        self.assertEqual(len(selected['identities']),138)
        self.assertEqual(sum(r['source']=='tsplib' for r in selected['identities']),42)
        self.assertFalse(any('reference_length' in r or 'coords' in r for r in selected['identities']))

    def test_crossed_deadline_excludes_late_improvement(self):
        item=synthetic_item()
        state=matrix_state(item['coords'],0,item['distance_convention'])
        choices=[]
        for tail in itertools.permutations(range(1,8)):
            tour=[0,*tail]
            value=independently_reprice(item['coords'],tour,item['distance_convention'])
            choices.append((value,tour))
        unique={value:tour for value,tour in choices}
        costs=sorted(unique,reverse=True)[:4]
        def update(index):
            state['best_length']=costs[index]
            state['best_tour']=np.asarray(unique[costs[index]],dtype=int)
        update(0)
        count=[0]
        def fake_run(current,work,rule=None):
            count[0]+=1;update(count[0])
            current['sweeps']+=1;current['delta_evaluations']+=work
        moments=iter([0.,.2,.3,.8,.9,1.2,1.3,5.2,5.21])
        method=dict(id='native_gls',kind='native_gls',aliases=[dict(alias='native_gls')])
        with patch.object(timing,'matrix_state',return_value=state),patch.object(timing,'run',side_effect=fake_run):
            result=timing.solve_timed(item,0,method,dict(deadline_seconds=[1.,5.]),clock=lambda:next(moments))
        one,five=result['records']
        self.assertEqual(one['completed_seconds'],.8)
        self.assertEqual(five['completed_seconds'],1.2)
        self.assertEqual(one['original_length'],costs[1])
        self.assertEqual(five['original_length'],costs[2])
        self.assertNotEqual(five['original_length'],costs[3])
        self.assertAlmostEqual(one['atomic_overrun_seconds'],.2)
        self.assertAlmostEqual(five['atomic_overrun_seconds'],.2)

    def test_late_initialization_is_unavailable_not_backfilled(self):
        method=dict(id='nn',kind='nn',aliases=[dict(alias='nn')])
        moments=iter([0.,1.1,1.2])
        result=timing.solve_timed(synthetic_item(),0,method,dict(deadline_seconds=[1.,5.]),clock=lambda:next(moments))
        self.assertEqual(result['records'][0]['status'],'unavailable')
        self.assertIsNone(result['records'][0]['best_tour'])
        self.assertEqual(result['records'][1]['status'],'available')
        self.assertEqual(result['completed_operations'],1)

    def test_failure_keeps_prior_completed_snapshot(self):
        method=dict(id='broken',kind='program',expression='d/(1+p)',aliases=[dict(alias='broken')])
        moments=iter([0.,.1,.2,.3])
        with patch.object(timing,'run',side_effect=ValueError('synthetic rule failure')):
            result=timing.solve_timed(synthetic_item(),0,method,dict(deadline_seconds=[1.,5.]),clock=lambda:next(moments))
        for row in result['records']:
            self.assertTrue(row['solver_failed'])
            self.assertEqual(row['status'],'available')
            self.assertEqual(row['completed_seconds'],.1)
            self.assertIsNone(row['fallback'])
            self.assertIn('synthetic rule failure',row['error'])

    def test_rule_factory_initialization_and_callback_are_inside_clock(self):
        method=dict(id='future-neural',kind='neural_direct',aliases=[dict(alias='future-neural')])
        events=[]
        def factory(actual_method,cfg):
            events.append('factory')
            return lambda d,p,s:d/(1+p)
        moments=iter([0.,.1,.2,5.1,5.2])
        def fake_run(state,work,rule=None):
            self.assertTrue(callable(rule))
            events.append('run-with-callback')
        with patch.object(timing,'run',side_effect=fake_run):
            result=timing.solve_timed(synthetic_item(),0,method,dict(deadline_seconds=[1.,5.]),
                                     clock=lambda:next(moments),rule_factory=factory)
        self.assertEqual(events,['factory','run-with-callback'])
        self.assertEqual(result['records'][1]['completed_seconds'],.1)
        self.assertAlmostEqual(result['records'][1]['atomic_overrun_seconds'],.1)

    def test_real_engine_integer_and_continuous_snapshots_reprice(self):
        primary=frozen_fixture()
        cfg=dict(deadline_seconds=[.01,.03],solver_seeds=[0])
        for convention in ('continuous_euclidean','tsplib_euc_2d'):
            item=synthetic_item(convention=convention)
            for method in collect_methods(primary):
                trajectory=timing.solve_timed(item,0,method,cfg)
                result=dict(status='completed',trajectories=[trajectory])
                timing.verify_task(result,dict(config=cfg,item=item,method=method),require_affinity=False)
                self.assertFalse(trajectory['solver_failed'])
                self.assertTrue(all(r['status']=='available' for r in trajectory['records']))
                self.assertLessEqual(trajectory['records'][1]['original_length'],trajectory['records'][0]['original_length'])

    def test_freeze_rejects_before_opening_prepared_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);primary=frozen_fixture();supplement=supplement_fixture(primary)
            atomic_json(root/'primary.json',primary)
            supplement['primary_freeze_sha256']=digest(root/'primary.json')
            supplement['status']='draft'
            atomic_json(root/'timing.json',supplement)
            with self.assertRaisesRegex(ValueError,'not frozen'):
                timing.evaluate(root/'missing-prepared',root/'primary.json',root/'timing.json',
                                root/'missing-manifest',root/'output')
            self.assertFalse((root/'output').exists())

    def test_source_and_primary_freezes_are_binding(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        timing.verify_timing_freeze(supplement,primary,'a'*64)
        supplement['files_sha256']['scripts/evaluate_final_timing.py']='f'*64
        with self.assertRaisesRegex(ValueError,'source hash mismatch'):
            timing.verify_timing_freeze(supplement,primary,'a'*64)

    def test_serial_task_recovery_and_idle_gate(self):
        primary=frozen_fixture();supplement=supplement_fixture(primary)
        supplement['protocol'].update(deadline_seconds=[.005,.01],solver_seeds=[0])
        calls=[]
        def fake_worker(request):
            calls.append(request['method']['id'])
            return dict(status='completed',trajectories=[timing.solve_timed(request['item'],0,request['method'],request['config'])])
        idle=lambda cfg:dict(passed=True,synthetic_fixture=True)
        with tempfile.TemporaryDirectory() as directory:
            result=timing.evaluate_items([synthetic_item()],primary,supplement,directory,dict(synthetic_fixture=True),
                task_runner=fake_worker,idle_sampler=idle,require_affinity=False)
            self.assertEqual(len(calls),4)
            before=signature(result)
            def forbidden(_):
                self.fail('A completed timing task was rerun')
            again=timing.evaluate_items([synthetic_item()],primary,supplement,directory,dict(synthetic_fixture=True),
                task_runner=forbidden,idle_sampler=forbidden,require_affinity=False)
            self.assertEqual(signature(again),before)
            target=Path(directory)/next(iter(result['tasks_sha256']))
            payload=timing.read(target);payload['result']['trajectories'][0]['records'][0]['completed_seconds']=100
            atomic_json(target,payload)
            with self.assertRaisesRegex(ValueError,'task changed'):
                timing.evaluate_items([synthetic_item()],primary,supplement,directory,dict(synthetic_fixture=True),
                    task_runner=forbidden,idle_sampler=forbidden,require_affinity=False)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'idle-load threshold'):
                timing.evaluate_items([synthetic_item()],primary,supplement,directory,dict(synthetic_fixture=True),
                    task_runner=forbidden,idle_sampler=lambda cfg:dict(passed=False),require_affinity=False)
            self.assertFalse((Path(directory)/'completed.json').exists())


if __name__=='__main__':
    unittest.main()
