"""Persistent-model timing contracts; only synthetic coordinates and fake models."""
from pathlib import Path
from contextlib import nullcontext
import sys
import tempfile
import unittest
from unittest.mock import patch

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'scripts'))
import evaluate_final_neural_timing as neural_timing
from prepare_final_inputs import atomic_json,digest,signature
from test_final_inputs import frozen_fixture,synthetic_item
from test_final_timing import supplement_fixture,synthetic_prepared_timing


class FakeTeacher:
    def __init__(self):
        self.reset_count=0
        self.total_calls=0
        self.profile={}

    def reset_profile(self):
        self.reset_count+=1
        self.profile=dict(calls=0,total_wall_seconds=0.)

    def __call__(self,d,p,state):
        self.total_calls+=1
        self.profile['calls']+=1
        return d/(1+p)


def fixtures():
    primary=frozen_fixture()
    primary['neural_protocol']=dict(device='cuda',threshold=.001)
    primary['neural_assets']=dict(synthetic_fixture=True)
    supplement=supplement_fixture(primary)
    supplement['protocol'].update(deadline_seconds=[.01,.025],solver_seeds=[0,1])
    supplement['neural_timing']=dict(model_residency='one_ensemble_per_serial_service',
        load_and_warmup_outside_route_clock=True,online_costs_inside_route_clock=True,
        warmup_nodes=[50,100,200,500],warmup_seed=77119,address_space_limit_gib=None,
        service_timeout_seconds=7200)
    return primary,supplement


class NeuralTimingContracts(unittest.TestCase):
    def test_neural_production_reverification_reads_disk_bindings_after_work(self):
        for changed_name in ('primary','supplement','manifest','data'):
            with self.subTest(changed=changed_name),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);primary,supplement=fixtures()
                paths=synthetic_prepared_timing(root,primary,supplement)
                def changed_during_work(*args,**kwargs):
                    path=paths[changed_name]
                    path.write_text(path.read_text(encoding='utf-8')+' ',encoding='utf-8')
                    kwargs['post_run_verifier']()
                    self.fail('Disk mutation must prevent completion')
                with patch.object(neural_timing,'verify_neural_timing'),\
                     patch.object(neural_timing,'select_timing_identities',return_value=supplement['timing_selection']),\
                     patch.object(neural_timing,'pinned_cpu',return_value=nullcontext()),\
                     patch.object(neural_timing,'evaluate_items',side_effect=changed_during_work),\
                     self.assertRaisesRegex(ValueError,'changed during evaluation'):
                    neural_timing.evaluate(paths['prepared'],paths['primary'],paths['supplement'],paths['manifest'],
                                           root/'out',dict(synthetic_source=True))

    def test_neural_end_verification_precedes_completion_and_rechecks_reuse(self):
        primary,supplement=fixtures()
        def changed():
            raise ValueError('Neural timing supplement changed during evaluation')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'supplement changed'):
                neural_timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                    teacher_loader=lambda:(FakeTeacher(),{}),idle_sampler=lambda cfg:dict(passed=True),
                    require_affinity=False,post_run_verifier=changed)
            self.assertFalse((Path(directory)/'completed.json').exists())
            def forbidden(*_):
                self.fail('Completed neural task must not reload/rerun after final validation failure')
            neural_timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                teacher_loader=forbidden,idle_sampler=forbidden,task_runner=forbidden,
                require_affinity=False,post_run_verifier=lambda:None)
            with self.assertRaisesRegex(ValueError,'supplement changed'):
                neural_timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                    teacher_loader=forbidden,idle_sampler=forbidden,task_runner=forbidden,
                    require_affinity=False,post_run_verifier=changed)

    def test_single_load_for_all_items_and_seeds_then_resume_without_load(self):
        primary,supplement=fixtures()
        teacher=FakeTeacher();loads=[]
        def loader():
            loads.append(1)
            return teacher,dict(synthetic_fixture=True,model_loads_in_service=1,
                                route_clocks_exclude_load_and_synthetic_warmup=True)
        idle=lambda cfg:dict(passed=True,synthetic_fixture=True)
        with tempfile.TemporaryDirectory() as directory:
            result=neural_timing.evaluate_items([synthetic_item(),synthetic_item(1)],primary,supplement,
                directory,dict(synthetic_fixture=True),teacher_loader=loader,idle_sampler=idle,require_affinity=False)
            self.assertEqual(len(loads),1)
            self.assertEqual(teacher.reset_count,4)
            self.assertGreater(teacher.total_calls,0)
            self.assertEqual(result['records'],8)
            self.assertEqual(result['failed_records'],0)
            self.assertEqual(len(result['services_sha256']),1)
            def forbidden(*_):
                self.fail('Completed service must not reload a model or rerun trajectories')
            again=neural_timing.evaluate_items([synthetic_item(),synthetic_item(1)],primary,supplement,
                directory,dict(synthetic_fixture=True),teacher_loader=forbidden,idle_sampler=forbidden,
                task_runner=forbidden,require_affinity=False)
            self.assertEqual(signature(result),signature(again))
            service=Path(directory)/next(iter(result['services_sha256']))
            old=neural_timing.read(service);old['model_loads_in_service']=2;atomic_json(service,old)
            with self.assertRaisesRegex(ValueError,'service records changed'):
                neural_timing.evaluate_items([synthetic_item(),synthetic_item(1)],primary,supplement,
                    directory,dict(synthetic_fixture=True),teacher_loader=forbidden,idle_sampler=forbidden,
                    task_runner=forbidden,require_affinity=False)

    def test_shared_neural_asset_verifier_and_no_gpu_as_limit(self):
        primary,supplement=fixtures()
        # These fixtures intentionally avoid real trained assets; verify that
        # the exact-work entry receives the same primary and explicit source.
        supplement['files_sha256'].update({p:digest(CODE/p) for p in neural_timing.NEURAL_TIMING_SOURCES})
        supplement['protocol'].update(deadline_seconds=[1.,5.],solver_seeds=[0,1,2,3,4])
        model_source=dict(archive=Path('synthetic-model-archive-not-read'))
        with patch('evaluate_final_neural.verify_neural_freeze',return_value={'device':'cuda'}) as shared:
            neural_timing.verify_neural_timing(supplement,primary,'a'*64,model_source)
            shared.assert_called_once_with(primary,model_source)
            supplement['neural_timing']['address_space_limit_gib']=2
            with self.assertRaisesRegex(ValueError,'2GiB'):
                neural_timing.verify_neural_timing(supplement,primary,'a'*64,model_source)

    def test_unfrozen_supplement_rejected_before_prepared_data(self):
        primary,supplement=fixtures()
        supplement['status']='draft'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            atomic_json(root/'primary.json',primary)
            supplement['primary_freeze_sha256']=digest(root/'primary.json')
            atomic_json(root/'timing.json',supplement)
            with self.assertRaisesRegex(ValueError,'not frozen'):
                neural_timing.evaluate(root/'no-prepared',root/'primary.json',root/'timing.json',
                                      root/'no-manifest',root/'out',{'archive':root/'no-model'})
            self.assertFalse((root/'out').exists())

    def test_idle_rejection_precedes_model_load_and_preserves_no_fake_result(self):
        primary,supplement=fixtures()
        def forbidden():
            self.fail('Busy host must not load model')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'before model load'):
                neural_timing.evaluate_items([synthetic_item()],primary,supplement,directory,{},
                    teacher_loader=forbidden,idle_sampler=lambda cfg:dict(passed=False),require_affinity=False)
            self.assertFalse((Path(directory)/'completed.json').exists())


if __name__=='__main__':
    unittest.main()
