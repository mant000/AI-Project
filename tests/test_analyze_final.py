"""Small synthetic audits; never open final coordinates or reference outcomes."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'scripts'))
from analyze_final import (analysis_protocol, audit_evaluation, audit_items,
    expected_methods, independent_cost, paired_interval, summarize_records)
from evaluate_final import evaluate_items
from prepare_final_inputs import atomic_json, digest, read, signature
from tsp.data import coordinate_hash
from tsp.programs import canonical_program
from test_final_inputs import frozen_fixture, synthetic_item


def analysis_fixture(failing=False):
    freeze = frozen_fixture()
    first = next(iter(freeze['programs']))
    second = canonical_program('d / 0' if failing else 'd')
    freeze['programs'][second['program_sha256']] = second
    seeds = [3101, 3102, 3103, 3104]
    freeze['aliases'] = [dict(alias=f'{arm}-{seed}', arm=arm, screening_seed=seed,
        budget_multiplier=4.0, program_sha256=first if arm == 'E' else second['program_sha256'])
        for arm in ('E', 'F') for seed in seeds]
    freeze['protocol']['exact_work_sweeps'] = 30
    freeze['protocol']['analysis'] = dict(screening_seeds=seeds, primary_left_arm='F', primary_right_arm='E',
        primary_budget_multiplier=4.0, bootstrap_draws=200, bootstrap_seed=5101, confidence_level=.95,
        primary_resampling='original_instances', stratification='source_group',
        group_weighting='original_instance_count', report_crossed_interval=True)
    items = [synthetic_item(0), synthetic_item(1, 'continuous_euclidean')]
    for index, item in enumerate(items):
        item['group'] = 'synthetic/' + item['distance_convention']
        item['coordinate_set_sha256'] = coordinate_hash(item['coords'])
        item['coordinate_float32_sha256'] = coordinate_hash(item['coords'], True)
        item['reference_tour'] = list(range(item['nodes']))
    return freeze, items


class FinalAnalysisTests(unittest.TestCase):
    def test_requires_exactly_four_paired_aliases_without_final_selection(self):
        freeze, _ = analysis_fixture()
        _, mapping = analysis_protocol(freeze)
        self.assertEqual(len(mapping), 8)
        freeze['aliases'].pop()
        with self.assertRaisesRegex(ValueError, 'exactly one frozen alias'):
            analysis_protocol(freeze)

    def test_primary_interval_uses_originals_after_seed_aggregation(self):
        freeze, _ = analysis_fixture()
        cfg = freeze['protocol']['analysis']
        # Replicate effects differ, but every original has the same four-seed
        # mean. Conditional-on-selection instance uncertainty is exactly zero.
        values = np.asarray([[-3.] * 3, [1.] * 3, [1.] * 3, [1.] * 3])
        primary = paired_interval(values, ['group'] * 3, cfg)
        crossed = paired_interval(values, ['group'] * 3, cfg, crossed=True)
        self.assertEqual((primary['mean_gap_pp'], primary['ci95_low'], primary['ci95_high']), (0., 0., 0.))
        self.assertLess(crossed['ci95_low'], 0)
        self.assertGreater(crossed['ci95_high'], 0)

    def test_shared_program_aliases_retain_all_twenty_logical_repetitions(self):
        freeze, items = analysis_fixture()
        first = next(iter(freeze['programs']))
        # One F repetition also chose E's exact program. It must still count.
        freeze['aliases'][-1]['program_sha256'] = first
        records = {}
        for method in expected_methods(freeze):
            for item in items:
                for seed in range(5):
                    records[(method['id'], item['instance_id'], seed)] = dict(
                        gap_percent=float(seed + (1 if method['id'] == 'program-' + first else 0)),
                        solver_failed=(method['id'] != 'program-' + first and seed == 0),
                        cpu_seconds=.1, wall_seconds=.2)
        summary, means = summarize_records(items, freeze, records)
        self.assertAlmostEqual(summary['contrasts']['all']['mean_gap_pp'], -.75)
        self.assertEqual(summary['arms']['F']['groups']['all']['logical_routes'], 40)
        self.assertEqual(summary['arms']['F']['groups']['all']['failed_logical_routes'], 6)
        self.assertEqual(len(means['arm_gap_percent']['F']), 4)
        self.assertEqual(summary['arms']['F']['distinct_selected_programs'], 2)

    def test_scalar_repricing_retains_integer_tsplib_objective(self):
        coords = [[0, 0], [.5, 0], [1.5, 0], [0, 2]]
        self.assertEqual(independent_cost(coords, [0, 1, 2, 3], 'tsplib_euc_2d'), 7.)
        self.assertNotEqual(independent_cost(coords, [0, 1, 2, 3], 'continuous_euclidean'), 7.)
        with self.assertRaisesRegex(ValueError, 'Invalid final tour'):
            independent_cost(coords, [0, 1, 1, 3], 'tsplib_euc_2d')

    def test_full_synthetic_audit_keeps_fallbacks_and_deduplicates_costs(self):
        freeze, items = analysis_fixture(failing=True)
        audit_items(items)
        with tempfile.TemporaryDirectory() as directory:
            identity = dict(synthetic_fixture=True)
            result = evaluate_items(items, freeze, directory, identity)
            records, costs, audit = audit_evaluation(directory, items, freeze, identity)
            summary, _ = summarize_records(items, freeze, records)
            self.assertEqual(audit['routes_repriced'], 50)
            self.assertEqual(audit['failures'], 10)
            self.assertEqual(costs['physical_unique_method_chunks'], 5)
            self.assertEqual(summary['arms']['F']['groups']['all']['failed_logical_routes'], 40)
            self.assertEqual(summary['arms']['F']['groups']['all']['failure_rate_percent'], 100.)
            self.assertFalse(costs['full_cpu_accounting_available'])
            self.assertEqual(costs['worker_cpu_unknown_chunks'], 0)
            # Verify a complete evidence rehash cannot conceal false route costs.
            target = Path(directory) / sorted(result['chunks_sha256'])[0]
            payload = read(target)
            payload['result']['records'][0]['original_length'] += 1
            payload['result_sha256'] = signature(payload['result'])
            atomic_json(target, payload)
            completed = read(Path(directory) / 'completed.json')
            completed['chunks_sha256'][target.relative_to(directory).as_posix()] = digest(target)
            atomic_json(Path(directory) / 'completed.json', completed)
            with self.assertRaisesRegex(ValueError, 'Final route cost mismatch'):
                audit_evaluation(directory, items, freeze, identity)


if __name__ == '__main__':
    unittest.main()
