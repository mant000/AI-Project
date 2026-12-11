"""Regression contracts for portable saved-result reproduction, not solver changes."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('reproduce_saved_results', Path(__file__).resolve().parents[1] / 'reproduction/reproduce_saved_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReproductionContracts(unittest.TestCase):
    def test_clocks_may_change_but_failure_and_cost_fields_must_not(self):
        original = {'at_utc': 'old', 'analysis_wall_seconds': 2, 'failures': 30, 'cost': {'cpu': 7}}
        module.compare_science(original, dict(original, at_utc='new', analysis_wall_seconds=4))
        for changed in (dict(original, failures=0), dict(original, cost={'cpu': 8})):
            with self.assertRaisesRegex(ValueError, 'Scientific'):
                module.compare_science(original, changed)

    def test_cpu_follows_allowed_set_and_rejects_old_host_specific_id(self):
        with patch.object(module.os, 'sched_getaffinity', return_value={2, 4}, create=True):
            self.assertEqual(module.allowed_cpu(None), 2)
            self.assertEqual(module.allowed_cpu(4), 4)
            with self.assertRaisesRegex(ValueError, 'affinity set'):
                module.allowed_cpu(111)

    def test_no_affinity_platform_accepts_default_only(self):
        with patch.object(module, 'os', spec=[]):
            self.assertIsNone(module.allowed_cpu(None))
            with self.assertRaisesRegex(ValueError, 'OS affinity'):
                module.allowed_cpu(0)


if __name__ == '__main__':
    unittest.main()
