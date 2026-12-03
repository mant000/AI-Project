"""Publication gates and missing-data aggregation; never runs an evaluator."""
import copy
import unittest
import export_full_final_values as e


class Contracts(unittest.TestCase):
    def test_equal_logical_weight_and_missing_original(self):
        row = dict(solver_seeds=e.SEEDS, gap_percent_by_seed=[1.]*5, failed_solver_seeds=0)
        # The same physical rule selected three times still gets three logical weights.
        other = dict(row, gap_percent_by_seed=[9.]*5, failed_solver_seeds=5)
        result = e.arm_original([row, row, row, other])
        self.assertEqual(result['mean_gap_percent_all_four_by_five'], 3.)
        self.assertEqual(result['failed_logical_seed_runs'], 5)
        missing = dict(other, gap_percent_by_seed=[9., None, 9., 9., 9.])
        result = e.arm_original([row, row, row, missing])
        self.assertIsNone(result['mean_gap_percent_all_four_by_five'])
        self.assertEqual(result['conditional_available_only'], 3.)
        self.assertEqual(result['available_logical_seed_runs'], 19)

    def test_full_gate_rejects_partial_selection_wrong_grid_identity(self):
        identity = dict(freeze_sha256=e.FREEZE, prepared_data_sha256=e.DATA)
        p = dict(status='passed', analyzed_routes=137310, no_methods_selected_from_final=True, identity=identity)
        s = dict(status='passed', scope='all_four_declared_supplements_only', audited_components=list(e.COMPONENTS),
                 no_methods_selected_from_final=True, identity=dict(identity, timing_freeze_sha256=e.TIMING))
        summary = dict(status='passed', scope=s['scope'], no_selection_from_final=True, identity=s['identity'],
                       protocol=dict(solver_seeds=e.SEEDS, deadline_seconds=[1., 5.]),
                       audit=[dict(component=k, records=v, status='passed', failed_records=10) for k, v in e.COMPONENTS.items()])
        e.validate((p, {}), (s, summary))  # Marked failures must not be censored by the gate.
        for key in ('primary_missing', 'partial_scope', 'lost_component', 'selection', 'wrong_seed', 'wrong_identity'):
            pp, ss, su = copy.deepcopy((p, s, summary))
            if key == 'primary_missing': pp['status'] = 'pending'
            if key == 'partial_scope': ss['scope'] = 'three_components_only'
            if key == 'lost_component': ss['audited_components'].pop()
            if key == 'selection': su['no_selection_from_final'] = False
            if key == 'wrong_seed': su['protocol']['solver_seeds'] = [0, 1, 2, 3]
            if key == 'wrong_identity': ss['identity']['timing_freeze_sha256'] = '0'*64
            with self.subTest(key=key), self.assertRaises(ValueError):
                e.validate((pp, {}), (ss, su))

    def test_paired_contrast_uses_intersection(self):
        aliases = [dict(study='common_pool', arm=arm, screening_seed=3101+i, program_sha256=arm+str(i))
                   for arm in ('E', 'F', 'random') for i in range(4)]
        metadata = {i: dict(source='s', group='s/g', nodes=50) for i in ('a', 'b')}
        means = []
        for deadline in (1., 5.):
            for alias in aliases:
                for identity in metadata:
                    gap = 1. if alias['arm'] == 'E' else (3. if identity == 'a' else 100.)
                    vector = [gap]*5
                    if alias['arm'] == 'E' and identity == 'b' and alias['screening_seed'] == 3101:
                        vector[0] = None
                    means.append(dict(component='cpu_timing', method='program-'+alias['program_sha256'],
                        deadline_seconds=deadline, instance_id=identity, solver_seeds=e.SEEDS,
                        gap_percent_by_seed=vector, failed_solver_seeds=0))
        tables, _ = e.arm_tables(means, aliases, metadata)
        contrasts = [r for r in tables if r.get('contrast') == 'F-E']
        self.assertEqual([r['paired_complete_originals'] for r in contrasts], [1, 1])
        self.assertEqual([r['mean_difference_pp'] for r in contrasts], [2., 2.])


if __name__ == '__main__':
    unittest.main()
