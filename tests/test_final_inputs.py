"""Synthetic-only checks for final freeze gates, objective semantics and recovery."""
import copy
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'scripts'))
from prepare_final_inputs import (ASSETS, REQUIRED_SOURCES, atomic_json, digest,
    parse_invit_reference, parse_tsplib, prepare, verify_freeze)
from evaluate_final import (collect_methods, evaluate_items, independently_reprice,
    matrix_state, solve_one, verify_chunk)
from tsp.data import coordinate_hash, distances, length
from tsp.programs import canonical_program
from tsp.solver import nearest_neighbor


def frozen_fixture():
    program = canonical_program('d/(1+p)')
    key = program['program_sha256']
    return dict(status='frozen', method_changes_after_final_prohibited=True,
        final_reference_costs_or_solver_results_read_before_freeze=False,
        programs={key: program}, aliases=[dict(alias='synthetic-standard', program_sha256=key)],
        protocol=dict(instances=1194, solver_seeds=[0, 1, 2, 3, 4], exact_work_sweeps=4,
            traditional_baselines=['nn', 'two_opt', 'native_gls'], chunk_instances=2,
            schedule_seed=12, failure_policy='record_and_nn_fallback', primary_comparison='synthetic-standard minus native_gls',
            seed_aggregation='Mean all five solver seeds within each original',
            worker_wall_timeout_seconds=20, worker_cpu_limit_seconds=15, max_workers=1),
        files_sha256={p: digest(CODE / p) for p in REQUIRED_SOURCES}, manifest_sha256='0' * 64,
        source_assets_sha256={p: '0' * 64 for p in ASSETS})


def synthetic_item(index=0, convention='tsplib_euc_2d'):
    coords = np.random.default_rng(910 + index).uniform(0, 20, (8, 2))
    d = distances(coords, convention)
    return dict(instance_id=f'synthetic:{index}', source='synthetic', group='synthetic/8',
        nodes=8, coords=coords.tolist(), reference_length=length(np.arange(8), d),
        distance_convention=convention)


class FinalInputTests(unittest.TestCase):
    def test_full_preparation_on_only_synthetic_archives(self):
        """Exercise all 1194 fixed roles using generated data in a temporary root."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data/raw').mkdir(parents=True)
            (root / 'data/author_received/data/tsp').mkdir(parents=True)
            rng = np.random.default_rng(47291)
            manifest = []

            def identity(source, source_file, line, coords, raw, file_hash='', convention='continuous_euclidean'):
                row = dict(instance_id=f'{source}:{Path(source_file).name}:{line}', source=source,
                    source_file=source_file, source_file_sha256=file_hash, source_line=line, nodes=len(coords),
                    project_use='final_fixture', coordinate_set_sha256=coordinate_hash(coords),
                    coordinate_float32_sha256=coordinate_hash(coords, True),
                    source_row_sha256=hashlib.sha256(raw).hexdigest(), distance_convention=convention)
                manifest.append(row)
                return row

            for n in (50, 100, 200):
                member = f'data/tsp/tsp{n}_test_concorde.txt'
                payload = []
                rows = []
                for line in range(1, 257):
                    coords = rng.uniform(0, 1, (n, 2))
                    raw = (' '.join(map(str, coords.ravel())) + ' output ' +
                           ' '.join(map(str, [*range(1, n + 1), 1])) + '\n').encode()
                    payload.append(raw)
                    rows.append(identity('joshi', member, line, coords, raw))
                data = b''.join(payload)
                (root / 'data/author_received' / member).write_bytes(data)
                for row in rows:
                    row['source_file_sha256'] = hashlib.sha256(data).hexdigest()
            with zipfile.ZipFile(root / 'data/raw/INViT_data.zip', 'w') as archive:
                for distribution in ('clustered1', 'explosion', 'implosion'):
                    member = f'data/data_farm/tsp/tsp100/tsp100_{distribution}.txt'
                    payload, references, rows = [], [], []
                    for line in range(1, 129):
                        coords = rng.uniform(0, 1, (100, 2))
                        raw = (' '.join(f'{x},{y}' for x, y in coords) + '\n').encode()
                        payload.append(raw)
                        cost = length(np.arange(100), distances(coords))
                        references.append(','.join(map(str, range(100))) + f' {cost} 0.0\n')
                        rows.append(identity('invit', member, line, coords, raw))
                    data = b''.join(payload)
                    archive.writestr(member, data)
                    archive.writestr(f'data/solution_farm/tsp100_{distribution}/Gurobi.txt', ''.join(references))
                    for row in rows:
                        row['source_file_sha256'] = hashlib.sha256(data).hexdigest()
            best = {}
            with tarfile.open(root / 'data/raw/ALL_tsp.tar.gz', 'w:gz') as archive:
                for index in range(42):
                    name = f'fixture{index:02d}'
                    coords = rng.integers(0, 10000, (51, 2)).astype(float)
                    text = (f'NAME: {name}\nTYPE: TSP\nDIMENSION: 51\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n' +
                            ''.join(f'{i + 1} {x} {y}\n' for i, (x, y) in enumerate(coords)) + 'EOF\n')
                    raw = text.encode()
                    compressed = gzip.compress(raw)
                    member = f'{name}.tsp.gz'
                    info = tarfile.TarInfo(member)
                    info.size = len(compressed)
                    archive.addfile(info, io.BytesIO(compressed))
                    identity('tsplib', member, 0, coords, raw, convention='tsplib_euc_2d')
                    best[name] = length(np.arange(51), distances(coords, 'tsplib_euc_2d'))
            atomic_json(root / 'data/raw/tsplib_best_known.json', best)
            manifest_path = root / 'manifest.csv'
            with manifest_path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
                writer.writeheader()
                writer.writerows(manifest)
            freeze = frozen_fixture()
            freeze['manifest_sha256'] = digest(manifest_path)
            freeze['source_assets_sha256'] = {p: digest(root / p) for p in ASSETS}
            atomic_json(root / 'freeze.json', freeze)
            result = prepare(root, manifest_path, root / 'freeze.json', root / 'prepared')
            self.assertEqual(result['original_instances'], 1194)
            self.assertEqual(sum(result['groups'].values()), 1194)
            self.assertTrue(result['reference_costs_opened_after_method_freeze'])
            records = [json.loads(line) for line in (root / 'prepared/instances.jsonl').read_text().splitlines()]
            self.assertEqual(sum(row['distance_convention'] == 'tsplib_euc_2d' for row in records), 42)
            self.assertEqual(len({r['coordinate_set_sha256'] for r in records}), 1194)
            self.assertEqual(prepare(root, manifest_path, root / 'freeze.json', root / 'prepared'), result)

    def test_freeze_rejected_before_manifest_or_final_asset_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            freeze = frozen_fixture()
            freeze['status'] = 'draft'
            atomic_json(root / 'freeze.json', freeze)
            with self.assertRaisesRegex(ValueError, 'not frozen'):
                prepare(root / 'nonexistent-data', root / 'no-manifest.csv', root / 'freeze.json', root / 'out')
            self.assertFalse((root / 'out').exists())

    def test_frozen_sources_and_programs_are_binding(self):
        freeze = frozen_fixture()
        verify_freeze(freeze)
        freeze['files_sha256']['src/tsp/solver.py'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
            verify_freeze(freeze)
        freeze = frozen_fixture()
        freeze['programs'][next(iter(freeze['programs']))]['expression'] = 'd'
        with self.assertRaisesRegex(ValueError, 'Expression/source mismatch'):
            verify_freeze(freeze)

    def test_tsplib_parser_and_half_up_objective(self):
        raw = b'NAME: fixture\nTYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n1 0 0\n2 0.5 0\n3 1.5 0\n4 0 2\nEOF\n'
        coords = parse_tsplib(raw, 4)
        self.assertEqual(distances(coords, 'tsplib_euc_2d')[0, 1], 1)
        self.assertEqual(independently_reprice(coords, [0, 1, 2, 3], 'tsplib_euc_2d'), 7)
        with self.assertRaisesRegex(ValueError, 'Unsupported TSPLIB'):
            parse_tsplib(raw.replace(b'EUC_2D', b'CEIL_2D'), 4)

    def test_integer_objective_initializes_route_and_all_caches(self):
        coords = np.array([[0, 0], [1.4, 0], [1.3, 0], [4, 1], [3, 3], [0, 4]])
        seed = next(s for s in range(100) if np.random.default_rng(s).integers(len(coords)) == 0)
        state = matrix_state(coords, seed, 'tsplib_euc_2d')
        integer = distances(coords, 'tsplib_euc_2d')
        expected = nearest_neighbor(integer, 0)
        continuous = nearest_neighbor(distances(coords), 0)
        self.assertNotEqual(expected.tolist(), continuous.tolist())
        np.testing.assert_array_equal(state['distance'], integer)
        np.testing.assert_array_equal(state['tour'], expected)
        np.testing.assert_array_equal(state['best_tour'], expected)
        self.assertEqual(state['current_length'], length(expected, integer))
        self.assertEqual(state['best_length'], state['current_length'])
        self.assertEqual(state['lambda_'], 0)
        self.assertFalse(state['penalties'].any())

    def test_all_baselines_and_programs_reprice_on_declared_objective(self):
        freeze = frozen_fixture()
        item = synthetic_item()
        for method in collect_methods(freeze):
            result = solve_one(item, 1, method, freeze['protocol'])
            self.assertFalse(result['solver_failed'], result.get('error'))
            self.assertEqual(result['original_length'], independently_reprice(item['coords'], result['best_tour'], item['distance_convention']))
            if method['kind'] in ('native_gls', 'program'):
                self.assertEqual(result['delta_evaluations'], 4 * 8 * 5 // 2)

    def test_failures_are_explicit_and_preserve_requested_alias(self):
        freeze = frozen_fixture()
        method = dict(id='invalid-rule', kind='program', aliases=[dict(alias='must-retain')], expression='d / 0')
        cfg = dict(freeze['protocol'], exact_work_sweeps=30)
        result = solve_one(synthetic_item(), 0, method, cfg)
        self.assertTrue(result['solver_failed'])
        self.assertEqual(result['fallback'], 'nn')
        self.assertEqual(result['aliases'], method['aliases'])
        self.assertTrue(result['error'])

    def test_chunk_resume_reprices_and_rejects_tampering(self):
        freeze = frozen_fixture()
        items = [synthetic_item(), synthetic_item(1, 'continuous_euclidean')]
        with tempfile.TemporaryDirectory() as directory:
            first = evaluate_items(items, freeze, directory, dict(synthetic_fixture=True))
            self.assertEqual(first['records'], 2 * 5 * 4)
            self.assertEqual(first['failures'], 0)
            with patch('evaluate_final.execute_chunk', side_effect=AssertionError('Must reuse completed chunks')):
                again = evaluate_items(items, freeze, directory, dict(synthetic_fixture=True))
            self.assertEqual(first['chunks_sha256'], again['chunks_sha256'])
            # Directory iteration can return a .started.json receipt first on
            # Linux. The completion manifest names only finished result chunks.
            chunk = Path(directory) / sorted(first['chunks_sha256'])[0]
            payload = json.loads(chunk.read_text())
            payload['result']['records'][0]['original_length'] += 1
            atomic_json(chunk, payload)
            with self.assertRaisesRegex(ValueError, 'chunk changed'):
                evaluate_items(items, freeze, directory, dict(synthetic_fixture=True))

    def test_invit_reference_validation(self):
        tour, cost, seconds = parse_invit_reference(b'1,2,3,4,1 10.0 2.0\n', 4)
        self.assertEqual(tour.tolist(), [0, 1, 2, 3])
        self.assertEqual((cost, seconds), (10., 2.))
        with self.assertRaises(ValueError):
            parse_invit_reference(b'1,1,3,4 10.0 2.0\n', 4)


if __name__ == '__main__':
    unittest.main()
