"""CPU-only decision contract checks; model fixtures run in the pinned GPU env."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tsp_legacy_value.neural_direct import choose_edge, RAW_SHA256, SEEDS


class NeuralDirectPortTests(unittest.TestCase):
    def test_fixed_three_seed_identity(self):
        self.assertEqual(SEEDS, (101, 202, 303))
        self.assertEqual(set(RAW_SHA256), set(SEEDS))

    def test_strict_threshold_population_uncertainty_and_stable_ties(self):
        edges = [(0, 1), (0, 2), (1, 2)]
        ref = edges[-1]
        self.assertEqual(choose_edge(edges, ref, [.001, -.1, 0], [0, 0, 0]), ref)
        self.assertEqual(choose_edge(edges, ref, [.02, .01, 0], [.03, 0, 0]), edges[1])
        self.assertEqual(choose_edge(edges, ref, [.02, .02, 0], [0, 0, 0]), edges[0])
        self.assertEqual(choose_edge(edges, ref, [.02, .001, 0], [.02, 0, 0]), ref)

    def test_invalid_or_tuned_predictions_rejected(self):
        edges = [(0, 1), (0, 2), (1, 2)]
        with self.assertRaises(ValueError):
            choose_edge(edges, edges[-1], [np.nan, 0, 0], [0, 0, 0])
        with self.assertRaises(ValueError):
            choose_edge(edges, edges[-1], [0, 0, 0], [-1, 0, 0])
        with self.assertRaisesRegex(ValueError, 'historical baseline'):
            choose_edge(edges, edges[-1], [0, 0, 0], [0, 0, 0], threshold=.002)


if __name__ == '__main__':
    unittest.main()
