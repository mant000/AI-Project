"""Independent audits using invented geometry and fake model/reference services."""
from pathlib import Path
import copy
import tempfile
import sys
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'scripts'))
import analyze_final_supplements as audit
import evaluate_final_references as refs
import evaluate_final_neural as neural
import evaluate_final_timing as timing
import evaluate_final_neural_timing as ntiming
from prepare_final_inputs import atomic_json, digest, read, signature
from test_final_inputs import frozen_fixture
from test_final_references import FakeBackend, item
from test_final_neural import FakeNeural
from test_final_timing import supplement_fixture


def setup_fixed(directory):
    items = [item(), item('tsplib_euc_2d')]
    cfg = dict(solver_seeds=[0, 1, 2, 3, 4], chunk_instances=1, schedule_seed=9082,
               max_trials=1000, exact_work_sweeps=200)
    identity = dict(synthetic=True)
    refs.evaluate_items(items, cfg, directory / 'refs', identity,
                        lambda _: FakeBackend('lehd_rrc10'))
    neural.evaluate_items(items, cfg, directory / 'neural', identity,
                          lambda _: FakeNeural(fail_integer=True))
    return items, cfg, identity


def trajectory(specimen, seed, method, cfg, late=False):
    moments = iter([0., 1.2 if late else .1, 1.3 if late else .2, 5.1, 5.2])
    result = timing.solve_timed(specimen, seed, method, cfg, clock=lambda: next(moments),
        rule_factory=(lambda m, c: (lambda d, p, s: d / (1 + p))) if method['kind'] == 'neural_direct' else None)
    if method['kind'] == 'neural_direct':
        result.update(neural_online_profile=dict(feature_wall_seconds=.01, inference_wall_seconds=.02),
                      online_profile_includes_late_atomic_work=True)
    return result


def setup_timing(directory, hard_cpu=False):
    items = [item(), item('tsplib_euc_2d')]
    primary = frozen_fixture()
    primary['neural_protocol'] = dict(device='cuda', threshold=.001)
    primary['neural_assets'] = dict(synthetic=True)
    supplement = supplement_fixture(primary)
    supplement['neural_timing'] = dict(service_timeout_seconds=7200, synthetic=True)
    cfg = supplement['protocol']
    identity = dict(synthetic=True)
    def worker(request):
        if hard_cpu and request['method']['kind'] != 'neural_direct':
            return timing.hard_worker_failure(request, dict(error='synthetic subprocess hard failure',
                request_sha256=signature(request), observed_wall_seconds=.25, command=['synthetic'],
                returncode=-9, stdout='', stderr='synthetic hard failure'))
        return dict(status='completed', cpu_affinity=[cfg['cpu_index']], subprocess_wall_seconds=30., worker_wall_seconds=29.,
            trajectories=[trajectory(request['item'], seed, request['method'], cfg,
                                     late=request['item']['distance_convention'] == 'tsplib_euc_2d' and seed == 0)
                          for seed in cfg['solver_seeds']])
    idle = lambda c: dict(passed=True, synthetic=True)
    timing.evaluate_items(items, primary, supplement, directory / 'cpu', identity,
                          task_runner=worker, idle_sampler=idle)
    def neural_worker(specimen, teacher, config):
        return worker(dict(item=specimen, method=ntiming.METHOD))
    ntiming.evaluate_items(items, primary, supplement, directory / 'neural_timing', identity,
        task_runner=neural_worker, teacher_loader=lambda: (object(), dict(synthetic=True)), idle_sampler=idle)
    return items, primary, supplement, identity


def rehash_result(study, relative, mutate):
    target = study / relative
    payload = read(target)
    mutate(payload['result'])
    payload['result_sha256'] = signature(payload['result'])
    atomic_json(target, payload)
    completed = read(study / 'completed.json')
    field = 'chunks_sha256' if relative.startswith('chunks/') else 'tasks_sha256'
    completed[field][relative] = digest(target)
    atomic_json(study / 'completed.json', completed)


class SupplementAnalysisContracts(unittest.TestCase):
    def test_fixed_coverage_failure_fallback_and_independent_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items, cfg, identity = setup_fixed(root)
            ref_rows, ref_costs, proof = audit.audit_fixed(root / 'refs', items, cfg, identity, 'references')
            neural_rows, neural_costs, neural_proof = audit.audit_fixed(root / 'neural', items, cfg, identity, 'neural_fixed_work')
            self.assertEqual((len(ref_rows), proof['failed_records']), (30, 10))
            self.assertEqual((len(neural_rows), neural_proof['failed_records']), (10, 5))
            self.assertFalse(ref_costs['full_project_cost_included'])
            self.assertFalse(neural_costs['fully_observable_total_cost'])
            completed = read(root / 'refs/completed.json')
            relative = next(iter(completed['chunks_sha256']))
            rehash_result(root / 'refs', relative, lambda r: r['records'][0].update(original_length=12345.))
            with self.assertRaisesRegex(ValueError, 'Independent supplement route cost'):
                audit.audit_fixed(root / 'refs', items, cfg, identity, 'references')

    def test_timing_missing_quality_and_physical_cost_not_doubled(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items, primary, supplement, identity = setup_timing(root)
            rows, costs, proof = audit.audit_timing(root / 'cpu', items, primary, supplement, identity, 'cpu_timing')
            nrows, ncosts, nproof = audit.audit_timing(root / 'neural_timing', items, primary, supplement, identity, 'neural_timing')
            self.assertEqual((len(rows), len(costs['trajectory_measurements'])), (80, 40))
            self.assertEqual((len(nrows), len(ncosts['trajectory_measurements'])), (20, 10))
            self.assertEqual(proof['unavailable_records'], 4)
            self.assertEqual(nproof['unavailable_records'], 1)
            tables, means = audit.summaries(rows + nrows, [0, 1, 2, 3, 4])
            selected = next(r for r in tables if r['component'] == 'neural_timing' and r['scope'] == 'all' and r['deadline_seconds'] == 1.)
            self.assertEqual((selected['complete_five_seed_originals'], selected['incomplete_originals']), (1, 1))
            self.assertEqual(selected['unavailable_records'], 1)
            self.assertFalse(selected['missing_quality_imputed'])
            self.assertEqual(selected['shared_full_trajectory_cost']['search_cpu_seconds']['observed_count'], 10)
            incomplete = next(r for r in means if r['component'] == 'neural_timing' and
                              r['deadline_seconds'] == 1. and r['instance_id'] == 'tsplib_euc_2d')
            self.assertIsNone(incomplete['mean_gap_percent_all_five'])
            self.assertIsNone(incomplete['gap_percent_by_seed'][0])
            self.assertIsNotNone(incomplete['mean_gap_percent_available_only'])

    def test_timing_rehashed_late_route_and_missing_seed_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items, primary, supplement, identity = setup_timing(root)
            complete = read(root / 'cpu/completed.json')
            relative = next(iter(complete['tasks_sha256']))
            rehash_result(root / 'cpu', relative,
                          lambda r: r['trajectories'][0]['records'][1].update(completed_seconds=5.001))
            with self.assertRaisesRegex(ValueError, 'Late timing result'):
                audit.audit_timing(root / 'cpu', items, primary, supplement, identity, 'cpu_timing')
            complete = read(root / 'neural_timing/completed.json')
            relative = next(iter(complete['tasks_sha256']))
            rehash_result(root / 'neural_timing', relative, lambda r: r['trajectories'].pop())
            with self.assertRaisesRegex(ValueError, 'solver-seed coverage'):
                audit.audit_timing(root / 'neural_timing', items, primary, supplement, identity, 'neural_timing')

    def test_hard_failure_null_costs_are_unknown_not_zero(self):
        specimen = item()
        method = dict(id='native_gls', kind='native_gls', aliases=[dict(alias='native_gls')])
        cfg = dict(deadline_seconds=[1., 5.])
        original = trajectory(specimen, 0, method, cfg)
        hard = copy.deepcopy(original)
        hard.update(hard_worker_failure=True, solver_failed=True, search_wall_seconds=None,
                    search_cpu_seconds=None, audit_wall_seconds=None, crossings=[])
        for row in hard['records']:
            row.update(status='unavailable', solver_failed=True, error='synthetic subprocess hard kill',
                       best_tour=None, original_length=None, gap_percent=None, completed_seconds=None,
                       atomic_overrun_seconds=None, independently_repriced=False)
        rows, costs = audit.audit_trajectory(hard, specimen, 0, method, cfg, 'cpu_timing', True)
        self.assertTrue(all(not r['available'] for r in rows))
        self.assertTrue(all(r['atomic_overrun_seconds'] is None for r in rows))
        self.assertIsNone(costs['search_cpu_seconds'])
        self.assertEqual(audit.measured_sum([costs], 'search_cpu_seconds'),
                         dict(known_sum=0., observed_count=0, missing_count=1))

    def test_terminal_hard_failure_entire_grid_and_receipt_are_audited(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items, primary, supplement, identity = setup_timing(root, hard_cpu=True)
            rows, costs, proof = audit.audit_timing(root / 'cpu', items, primary, supplement, identity, 'cpu_timing')
            self.assertEqual((proof['records'], proof['failed_records'], proof['unavailable_records']), (80, 80, 80))
            self.assertEqual(costs['unknown_hard_worker_costs'], 8)
            self.assertEqual(costs['trajectory_cost_totals']['search_cpu_seconds']['missing_count'], 40)
            self.assertEqual(costs['task_cost_totals']['subprocess_wall_seconds']['known_sum'], 2.)
            tables, _ = audit.summaries(rows, [0, 1, 2, 3, 4])
            self.assertTrue(all(r['mean_gap_percent_complete_originals'] is None for r in tables))
            self.assertTrue(all(r['mean_gap_percent_available_only'] is None for r in tables))

    def test_model_load_hash_binding_and_interrupted_cost_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items, cfg, identity = setup_fixed(root)
            study = root / 'neural'
            marker = next((study / 'chunks').glob('*.started.json'))
            row = read(marker)
            row['prior_interrupted_attempt'] = dict(attempt='synthetic-killed-attempt')
            atomic_json(marker, row)
            _, costs, _ = audit.audit_fixed(study, items, cfg, identity, 'neural_fixed_work')
            self.assertEqual(len(costs['unknown_interrupted_attempts']), 1)
            self.assertIsNone(costs['unknown_interrupted_attempts'][0]['consumed_gpu_seconds'])
            atomic_json(study / 'model_loads/unlisted.json', dict(wall_seconds=42.))
            with self.assertRaisesRegex(ValueError, 'Missing/extra model-load'):
                audit.audit_fixed(study, items, cfg, identity, 'neural_fixed_work')

    def test_unfrozen_analysis_rejected_before_missing_prepared_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / 'primary.json', dict(status='draft'))
            atomic_json(root / 'timing.json', {})
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                audit.analyze(root / 'no-data', root / 'primary.json', root / 'timing.json',
                    root / 'no-refs', root / 'no-neural', root / 'no-cpu', root / 'no-neural-time', root / 'out')
            self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
