"""Scientific accounting checks for the independent shared-pool experiment."""
import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_pool_screening as screening
from analyze_pool_screening import analyze, paired_interval, summarize
from tsp.data import distances, length
from tsp.programs import canonical_program


class Accounting(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(fragment_budget_fraction=.5,fragment_top_k=1)
        self.programs=['p','q']
        self.pairs=[['s50a','s100a'],['s50b','s100b']]
        self.records={}
        for pair in self.pairs:
            for iid in pair:
                self.records[('bank',iid,None)]=dict(mode='bank',worker_cpu_seconds=1,status='ok')
                for sha in self.programs:
                    for mode in ('fragment','endpoint'):
                        self.records[(mode,iid,sha)]=dict(mode=mode,worker_cpu_seconds=1,status='ok',
                            gap_percent=(0 if sha=='q' else 1))

    def test_bank_and_repeated_endpoint_are_both_charged(self):
        # One fragment block costs 2 banks + 4 branches = 6. Its shortlist
        # endpoint block costs another 2, although these originals were seen.
        result=screening.replay_arm('F',12,self.pairs,self.programs,self.records,self.cfg)
        self.assertEqual(result['selected_program_sha256'],'q')
        self.assertEqual(result['spent_cpu_seconds'],10)
        self.assertEqual(result['ledger'][0]['bank_cpu_seconds'],2)
        self.assertEqual(len(result['fragment_instances']),2)
        self.assertEqual(len(result['endpoint_instances']),4)
        again=screening.replay_arm('F',12,self.pairs,self.programs,self.records,self.cfg)
        self.assertEqual(again['spent_cpu_seconds'],10)  # cache is not free

    def test_unaffordable_outcomes_cannot_change_selection(self):
        result=screening.replay_arm('E',4,self.pairs,self.programs,self.records,self.cfg)
        for iid in self.pairs[1]:
            self.records[('endpoint',iid,'p')]['gap_percent']=-10000
        other=screening.replay_arm('E',4,self.pairs,self.programs,self.records,self.cfg)
        self.assertEqual(result['selected_program_sha256'],other['selected_program_sha256'])
        self.assertEqual(other['spent_cpu_seconds'],4)

    def test_fragment_cannot_use_free_fallback(self):
        result=screening.replay_arm('F',10,self.pairs,self.programs,self.records,self.cfg)
        self.assertEqual(result['status'],'insufficient_budget')
        self.assertIsNone(result['selected_program_sha256'])

    def test_original_instance_interval_and_gate(self):
        values=np.zeros((4,4))
        result=paired_interval(values,[50,50,100,100],200,4101)
        self.assertEqual(result['ci95_high'],0)
        cfg=dict(screening_seeds=[1,2,3,4],budget_multipliers=[1],primary_budget_multiplier=1,
                 bootstrap_seed=4101,bootstrap_draws=200)
        selections=[dict(arm=arm,screening_seed=seed,budget_multiplier=1,budget_cpu_seconds=10,
                         selected_program_sha256='p',status='selected',spent_cpu_seconds=5,
                         unspent_cpu_seconds=5) for arm in ('E','F','random') for seed in cfg['screening_seeds']]
        result=summarize(selections,{'p':np.ones(4)},list('abcd'),[50,50,100,100],cfg)
        self.assertFalse(result['screening_gate_passed'])

    def test_freeze_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'frozen.json'
            screening.freeze_or_check(path,dict(identity={'config':'a'}))
            with self.assertRaises(ValueError):
                screening.freeze_or_check(path,dict(identity={'config':'b'}))

    def test_second_writer_is_rejected_and_lock_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            with screening.output_lock(directory):
                with self.assertRaisesRegex(RuntimeError,'Another process holds'):
                    with screening.output_lock(directory):
                        self.fail('second writer acquired lock')
            with screening.output_lock(directory):
                pass


class SyntheticEndToEnd(unittest.TestCase):
    def test_freeze_then_evaluate_audit_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prepare=root/'prepare';prepare.mkdir()
            cfg=dict(screening_seeds=[3101,3102,3103,3104],screening_solver_seed=0,
                     evaluation_solver_seeds=[0,1],fragment_budget_fraction=.5,fragment_top_k=2,
                     budget_multipliers=[.5,1,2,4],primary_budget_multiplier=4,
                     pilot_instances_per_size=1,full_instances_per_size=2,cpu_host_hours_cap=1,
                     bootstrap_seed=4101,bootstrap_draws=200,trajectory_seed=17,continuation_seed=71,
                     delta_budget_by_nodes={'14':18480,'16':26400},state_work_fractions=[.5],
                     trajectory_expressions=['d/(1+p)'],fragment_fraction_of_remaining=.25)
            for role,offset in [('screening',100),('evaluation',200)]:
                items=[]
                for n in (14,16):
                    for i in range(2):
                        xy=np.random.default_rng(offset+n+i).uniform(size=(n,2))
                        items.append(dict(instance_id=f'{role}-{n}-{i}',nodes=n,coords=xy.tolist(),
                                          reference_length=length(np.arange(n),distances(xy))))
                screening.write(prepare/f'{role}_instances.json',items)
            screening.write(root/'config.json',cfg)
            screening.write(root/'pool.json',dict(programs=[canonical_program(x) for x in
                ['d/(1+p)','d/(1+0.25*p)','(d-mean_d)/(1+p)']]))
            args=argparse.Namespace(config=root/'config.json',prepare=prepare,pool=root/'pool.json',
                                    output=root/'run',workers=1)
            original_read=screening.read
            def guarded_read(path):
                if Path(path).name=='evaluation_instances.json':
                    self.assertTrue((args.output/'selections_frozen.json').exists())
                return original_read(path)
            with patch.object(screening,'read',side_effect=guarded_read):
                screening.run_study(args)
            completed_digest=screening.digest(args.output/'completed.json')
            analyze(argparse.Namespace(study=args.output,prepare=prepare,output=root/'analysis'))
            self.assertEqual(screening.read(root/'analysis/summary.json')['status'],'passed')
            screening.run_study(args)
            self.assertEqual(screening.digest(args.output/'completed.json'),completed_digest)
            # Model an interrupted evaluation: the opening freeze survives,
            # even if no completed marker exists. Changed evaluation content
            # must be rejected before another evaluation task is submitted.
            (args.output/'completed.json').unlink()
            evaluation=screening.read(prepare/'evaluation_instances.json')
            evaluation[0]['unrequested_change']='changed after opening'
            screening.write(prepare/'evaluation_instances.json',evaluation)
            actual_ensure=screening.ensure_measurements
            def no_new_evaluation(output,role,*rest,**kwargs):
                self.assertNotEqual(role,'evaluation')
                return actual_ensure(output,role,*rest,**kwargs)
            with patch.object(screening,'ensure_measurements',side_effect=no_new_evaluation):
                with self.assertRaisesRegex(ValueError,'Frozen identity changed'):
                    screening.run_study(args)
            cfg['fragment_top_k']=1;screening.write(root/'config.json',cfg)
            with self.assertRaises(ValueError):
                screening.run_study(args)


if __name__=='__main__':
    unittest.main()
