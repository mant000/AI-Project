"""Invented geometry and fake author backends; no final files or GPU are read."""
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_final_references as refs


def item(convention='continuous_euclidean'):
    return dict(instance_id=convention, source='synthetic', group='synthetic/' + convention,
                nodes=6, coords=[[0., 0.], [1.2, 0.], [2.4, .7], [2.2, 1.8], [1., 2.3], [0., 1.1]],
                reference_length=10., reference_tour=[5, 4, 3, 2, 1, 0], distance_convention=convention)


class FakeBackend:
    def __init__(self, fail_method=None):
        self.calls = []
        self.fail_method = fail_method

    def solve(self, method, coords, seed, distance_mode):
        self.calls.append((method, coords, seed, distance_mode))
        if method == self.fail_method:
            raise RuntimeError('Invented solver failure')
        tour = list(range(len(coords)))
        return dict(best_tour=tour, original_length=refs.independently_reprice(coords, tour, distance_mode),
                    max_trials=1000, integer_input_scale=1 if distance_mode == 'tsplib_euc_2d' else 1000000,
                    rrc_budget=0 if method == 'lehd_greedy' else 10, model_input_reference_tour=False,
                    tsplib_global_minmax_normalization=distance_mode == 'tsplib_euc_2d')


class ReferenceContracts(unittest.TestCase):
    def test_reference_information_cannot_enter_backend(self):
        backend = FakeBackend()
        original = item()
        changed = dict(original, reference_length=9999., reference_tour=list(range(6)))
        first = refs.solve_reference(original, 2, 'lehd_rrc10', backend)
        second = refs.solve_reference(changed, 2, 'lehd_rrc10', backend)
        self.assertEqual(backend.calls[0], backend.calls[1])
        self.assertEqual(first['best_tour'], second['best_tour'])
        self.assertEqual(first['original_length'], second['original_length'])
        self.assertNotEqual(first['gap_percent'], second['gap_percent'])

    def test_tsplib_integer_objective_and_external_protocol(self):
        specimen = item('tsplib_euc_2d')
        backend = FakeBackend()
        for method in refs.METHODS:
            row = refs.solve_reference(specimen, 1, method, backend)
            self.assertFalse(row['solver_failed'])
            self.assertEqual(row['original_length'], round(row['original_length']))
            refs.verify_chunk(dict(status='completed', records=[row]), [specimen], [1], method)
        continuous = refs.independently_reprice(specimen['coords'], list(range(6)), 'continuous_euclidean')
        self.assertNotEqual(continuous, row['original_length'])
        self.assertTrue(all(call[-1] == 'tsplib_euc_2d' for call in backend.calls))

    def test_failure_and_integer_overflow_use_marked_nn(self):
        specimen = item('tsplib_euc_2d')
        failed = refs.solve_reference(specimen, 0, 'lehd_rrc10', FakeBackend('lehd_rrc10'))
        self.assertTrue(failed['solver_failed'])
        self.assertEqual(failed['fallback'], 'nn')
        refs.verify_chunk(dict(status='completed', records=[failed]), [specimen], [0], 'lehd_rrc10')
        huge = dict(item(), coords=(np.asarray(item()['coords']) * 1e10).tolist())
        backend = FakeBackend()
        guarded = refs.solve_reference(huge, 0, 'lkh1000', backend)
        self.assertTrue(guarded['solver_failed'])
        self.assertEqual(backend.calls, [])
        self.assertIn('32-bit', guarded['error'])

    def test_all_methods_seeds_resumption_and_tamper_rejection(self):
        cfg = dict(methods=refs.METHODS, solver_seeds=[0, 1], chunk_instances=1, schedule_seed=9082)
        specimens = [item(), item('tsplib_euc_2d')]
        backend = FakeBackend('lehd_rrc10')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            load_record = output / 'model_loads' / 'synthetic.json'
            refs.atomic_json(load_record, dict(wall_seconds=1.))
            first = refs.evaluate_items(specimens, cfg, output, {'synthetic': True}, lambda _: backend)
            self.assertEqual(first['records'], 12)
            self.assertEqual(first['failures'], 4)
            self.assertEqual(len(backend.calls), 12)
            def no_calls(_):
                self.fail('A completed failed or successful reference must not be retried')
            resumed = refs.evaluate_items(specimens, cfg, output, {'synthetic': True}, no_calls)
            self.assertEqual(first, resumed)
            refs.atomic_json(load_record, dict(wall_seconds=0.))
            with self.assertRaisesRegex(ValueError, 'model load records changed'):
                refs.evaluate_items(specimens, cfg, output, {'synthetic': True}, no_calls)
            refs.atomic_json(load_record, dict(wall_seconds=1.))
            target = next((output / 'chunks').glob('*-lkh1000.json'))
            changed = refs.read(target)
            changed['result']['records'][0]['original_length'] += 1
            refs.atomic_json(target, changed)
            with self.assertRaisesRegex(ValueError, 'chunk changed'):
                refs.evaluate_items(specimens, cfg, output, {'synthetic': True}, no_calls)

    def test_invalid_freeze_rejected_before_prepared_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = root / 'freeze.json'
            refs.atomic_json(freeze, dict(status='not-frozen'))
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                refs.evaluate(root, root / 'does-not-exist', freeze, root / 'output')


if __name__ == '__main__':
    unittest.main()
