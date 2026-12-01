"""Synthetic rule/geometry only: no real final inputs, weights, Torch or GPU."""
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_final_neural as neural


def item(convention='continuous_euclidean'):
    return dict(instance_id=convention, source='synthetic', group='synthetic/' + convention,
                nodes=6, coords=[[0., 0.], [1.2, 0.], [2.4, .7], [2.2, 1.8], [1., 2.3], [0., 1.1]],
                reference_length=10., reference_tour=[5, 4, 3, 2, 1, 0], distance_convention=convention)


def config():
    return dict(solver_seeds=[0, 1], exact_work_sweeps=200, chunk_instances=1, schedule_seed=9083)


class FakeNeural:
    def __init__(self, fail_integer=False):
        self.fail_integer, self.preparations, self.solves, self.observed = fail_integer, 0, 0, []
        self.profile = {}

    def prepare(self):
        self.preparations += int(self.preparations == 0)

    def reset_profile(self):
        self.solves += 1
        self.profile = dict(calls=0, feature_wall_seconds=0., inference_wall_seconds=0.)

    def synchronize(self):
        pass

    def __call__(self, d, p, state):
        assert not any('reference' in name for name in state)
        assert state['distance'].shape == (len(state['coords']),) * 2
        self.observed.append((state['coords'].tolist(), state['distance'].tolist()))
        if self.fail_integer and np.array_equal(state['distance'], np.round(state['distance'])):
            raise RuntimeError('Invented neural inference failure after partial search')
        self.profile['calls'] += 1
        return d / (1 + p)


class NeuralContracts(unittest.TestCase):
    def test_scoring_reference_cannot_enter_rule_and_tsplib_is_integer(self):
        specimen = item('tsplib_euc_2d')
        changed = dict(specimen, reference_length=9999., reference_tour=list(range(6)))
        first_backend, second_backend = FakeNeural(), FakeNeural()
        first = neural.solve_neural(specimen, 1, config(), first_backend)
        second = neural.solve_neural(changed, 1, config(), second_backend)
        self.assertFalse(first['solver_failed'])
        self.assertGreater(len(first_backend.observed), 0)
        self.assertEqual(first_backend.observed, second_backend.observed)
        self.assertEqual(first['best_tour'], second['best_tour'])
        self.assertEqual(first['original_length'], second['original_length'])
        self.assertNotEqual(first['gap_percent'], second['gap_percent'])
        self.assertEqual(first['original_length'], round(first['original_length']))
        self.assertEqual(first['delta_evaluations'], 200 * 6 * 3 // 2)
        self.assertEqual(first['neural_profile']['calls'], first['penalty_events'])
        self.assertEqual(specimen['coords'], item()['coords'])
        for _, matrix in first_backend.observed:
            np.testing.assert_array_equal(matrix, np.round(matrix))
        neural.verify_chunk(dict(status='completed', records=[first]), [specimen], dict(config(), solver_seeds=[1]))

    def test_failed_inference_retains_partial_work_and_scores_seeded_nn(self):
        specimen = item('tsplib_euc_2d')
        failed = neural.solve_neural(specimen, 0, config(), FakeNeural(fail_integer=True))
        self.assertTrue(failed['solver_failed'])
        self.assertEqual(failed['fallback'], 'nn')
        self.assertGreater(failed['delta_evaluations'], 0)
        self.assertLess(failed['delta_evaluations'], failed['requested_delta_evaluations'])
        self.assertGreater(failed['service_wall_seconds'], 0)
        self.assertIn('Invented neural inference failure', failed['error'])
        neural.verify_chunk(dict(status='completed', records=[failed]), [specimen], dict(config(), solver_seeds=[0]))

    def test_complete_successes_and_failures_are_immutable_on_resume(self):
        specimens, backend = [item(), item('tsplib_euc_2d')], FakeNeural(fail_integer=True)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            load_record = output / 'model_loads' / 'synthetic.json'
            neural.atomic_json(load_record, dict(wall_seconds=1.))
            first = neural.evaluate_items(specimens, config(), output, {'synthetic': True}, lambda _: backend)
            self.assertEqual((first['records'], first['failures']), (4, 2))
            self.assertEqual((backend.solves, backend.preparations), (4, 1))
            def no_calls(_):
                self.fail('Completed successful or failed neural routes must not be retried')
            second = neural.evaluate_items(specimens, config(), output, {'synthetic': True}, no_calls)
            self.assertEqual(first, second)
            neural.atomic_json(load_record, dict(wall_seconds=0.))
            with self.assertRaisesRegex(ValueError, 'model load records changed'):
                neural.evaluate_items(specimens, config(), output, {'synthetic': True}, no_calls)
            neural.atomic_json(load_record, dict(wall_seconds=1.))
            with self.assertRaisesRegex(ValueError, 'schedule changed'):
                neural.evaluate_items(specimens, dict(config(), schedule_seed=55), output, {'synthetic': True}, no_calls)
            target = next((output / 'chunks').glob('*-neural_direct.json'))
            changed = neural.read(target)
            changed['result']['records'][0]['original_length'] += 1
            neural.atomic_json(target, changed)
            with self.assertRaisesRegex(ValueError, 'chunk changed'):
                neural.evaluate_items(specimens, config(), output, {'synthetic': True}, no_calls)

    def test_interrupted_chunk_cost_is_unknown_and_resume_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = FakeNeural()
            with patch.object(neural, 'solve_neural', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    neural.evaluate_items([item()], config(), directory, {'synthetic': True}, lambda _: backend)
            self.assertFalse((Path(directory) / 'completed.json').exists())
            recovered = neural.evaluate_items([item()], config(), directory, {'synthetic': True}, lambda _: backend)
            self.assertFalse(recovered['all_service_attempt_costs_observed'])
            self.assertEqual(recovered['interrupted_chunks_recovered'], 1)
            self.assertEqual(recovered['records'], 2)
            self.assertTrue(next((Path(directory) / 'chunks').glob('*.started.json')).exists())

    def test_invalid_freeze_precedes_data_read_and_wrong_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = root / 'freeze.json'
            neural.atomic_json(freeze, dict(status='not-frozen'))
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                neural.evaluate({'legacy_root': root / 'missing-models'}, root / 'missing-data', freeze, root / 'output')
            archive = root / 'wrong.tar.gz'
            archive.write_bytes(b'synthetic wrong weights')
            with self.assertRaisesRegex(ValueError, 'archive hash mismatch'):
                neural.asset_identity(archive=archive)


if __name__ == '__main__':
    unittest.main()
