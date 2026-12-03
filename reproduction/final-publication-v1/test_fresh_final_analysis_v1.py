import copy
import unittest
from run_fresh_final_analysis_v1 import gate,same_science


class FrozenReanalysis(unittest.TestCase):
    def test_original_full_gate_and_no_selection(self):
        p=dict(status='passed',analyzed_routes=137310,no_methods_selected_from_final=True)
        s=dict(status='passed',no_methods_selected_from_final=True,scope='all_four_declared_supplements_only',
               audited_components=['references','neural_fixed_work','cpu_timing','neural_timing'])
        c=dict(status='both_scientific_audits_passed_and_remaining_outputs_backed_up',scientific_evaluation_acceptance=True)
        gate(p,s,c,'0\n')
        for mutation in ('pending','missing_component','selected','pipeline_failed'):
            pp,ss,cc=copy.deepcopy((p,s,c));exitcode='0'
            if mutation=='pending':cc['status']='waiting_only_no_work_launched'
            if mutation=='missing_component':ss['audited_components'].pop()
            if mutation=='selected':pp['no_methods_selected_from_final']=False
            if mutation=='pipeline_failed':exitcode='1'
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):gate(pp,ss,cc,exitcode)

    def test_only_declared_run_metadata_may_differ(self):
        old=dict(at_utc='old',analysis_wall_seconds=1.,costs=dict(wall=10.),contrast=.055,failures=20)
        new=dict(old,at_utc='new',analysis_wall_seconds=2.)
        same_science(old,new)
        for key in ('costs','contrast','failures'):
            changed=copy.deepcopy(new);changed[key]=None
            with self.subTest(key=key),self.assertRaises(ValueError):same_science(old,changed)


if __name__=='__main__':unittest.main()
