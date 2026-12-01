"""Open the fixed final identities only after a complete method/source freeze.

The CLI never selects identities by outcome. Source archives are read in place;
no archive member is extracted to the filesystem. All file hashes are SHA-256.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time
import zipfile

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from tsp.data import coordinate_hash, distances, length, parse_author, validate_tour
from tsp.programs import canonical_program

ASSETS = [f'data/author_received/data/tsp/tsp{n}_test_concorde.txt' for n in (50, 100, 200)] + [
    'data/raw/INViT_data.zip', 'data/raw/ALL_tsp.tar.gz', 'data/raw/tsplib_best_known.json']
REQUIRED_SOURCES = ['scripts/prepare_final_inputs.py', 'scripts/evaluate_final.py',
                    'src/tsp/__init__.py', 'src/tsp/data.py', 'src/tsp/solver.py', 'src/tsp/programs.py']


def digest(path):
    """Stream a file hash without parsing its contents."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    """Publish a complete JSON record by same-directory atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), 'Path escapes its declared root: ' + relative)
    return path


def normalized_programs(freeze):
    """Canonicalize every frozen program; aliases never select a winning seed."""
    programs = freeze.get('programs')
    require(isinstance(programs, dict) and programs, 'Freeze needs nonempty programs')
    result = {}
    for key, entry in programs.items():
        require(isinstance(entry, dict), 'Program record must be an object')
        p = canonical_program(entry.get('source', entry.get('expression', '')))
        require(key == p['program_sha256'], 'Program dictionary key is not its canonical hash')
        require(entry.get('program_sha256', key) == key, 'Program hash mismatch')
        if 'expression' in entry:
            require(canonical_program(entry['expression'])['program_sha256'] == key, 'Expression/source mismatch')
        result[key] = p
    aliases = freeze.get('aliases')
    require(isinstance(aliases, list) and aliases, 'Freeze needs explicit logical aliases')
    names = set()
    for alias in aliases:
        require(isinstance(alias, dict), 'Alias must be an object')
        name = alias.get('alias')
        require(isinstance(name, str) and name and name not in names, 'Alias names must be unique')
        require(alias.get('program_sha256') in result, 'Alias references an unfrozen program')
        names.add(name)
    require({a['program_sha256'] for a in aliases} == set(result), 'Every frozen program needs an alias')
    return result, aliases


def verify_freeze(freeze, code=CODE):
    """Validate semantics and all executable source hashes before any data read."""
    require(freeze.get('status') == 'frozen', 'Method protocol is not frozen')
    require(freeze.get('method_changes_after_final_prohibited') is True, 'Missing no-retuning commitment')
    require(freeze.get('final_reference_costs_or_solver_results_read_before_freeze') is False,
            'Freeze must declare that final outcomes were not read')
    programs, aliases = normalized_programs(freeze)
    cfg = freeze.get('protocol', {})
    require(cfg.get('instances') == 1194, 'Final protocol must contain the fixed 1194 originals')
    require(cfg.get('solver_seeds') == [0, 1, 2, 3, 4], 'Freeze must retain all five solver seeds')
    require(type(cfg.get('exact_work_sweeps')) is int and cfg['exact_work_sweeps'] > 0,
            'Freeze needs a positive exact_work_sweeps budget')
    require(set(cfg.get('traditional_baselines', [])) == {'nn', 'two_opt', 'native_gls'},
            'All three traditional baselines are required')
    require(type(cfg.get('chunk_instances')) is int and cfg['chunk_instances'] > 0, 'Invalid chunk size')
    require(type(cfg.get('schedule_seed')) is int, 'Freeze needs a schedule seed')
    require(cfg.get('failure_policy') == 'record_and_nn_fallback', 'Unsupported failure policy')
    require(bool(cfg.get('primary_comparison')) and bool(cfg.get('seed_aggregation')),
            'Freeze needs a primary comparison and seed aggregation rule')
    require(cfg.get('external_baselines', []) == [],
            'External solvers need a separately implemented and frozen evaluator; none are silently skipped')
    require(cfg.get('deadline_seconds', []) == [],
            'This evaluator implements exact work only; wall-clock comparisons need a separate frozen protocol')
    hashes = freeze.get('files_sha256', {})
    require(set(REQUIRED_SOURCES) <= set(hashes), 'Freeze omits an evaluator/solver source dependency')
    for name, expected in hashes.items():
        require(digest(safe_path(code, name)) == expected, 'Frozen source hash mismatch: ' + name)
    require(isinstance(freeze.get('manifest_sha256'), str) and len(freeze['manifest_sha256']) == 64,
            'Freeze needs the historical identity manifest SHA-256')
    assets = freeze.get('source_assets_sha256', {})
    require(set(ASSETS) <= set(assets), 'Freeze omits a source archive or reference-file hash')
    require(all(isinstance(v, str) and len(v) == 64 for v in assets.values()), 'Invalid asset hash')
    return cfg, programs, aliases


def validate_manifest(manifest):
    """Enforce original first-row selection and identity isolation without coordinates."""
    selected = [r for r in manifest if r['project_use'].startswith('final')]
    require(len(selected) == 1194, 'Expected exactly 1194 final identities')
    require(len({r['instance_id'] for r in selected}) == 1194, 'Duplicate final IDs')
    counts = Counter((r['source'], int(r['nodes'])) for r in selected)
    require(all(counts[('joshi', n)] == 256 for n in (50, 100, 200)), 'Wrong Joshi counts')
    require(sum(r['source'] == 'tsplib' for r in selected) == 42, 'Wrong TSPLIB count')
    require(sum(r['source'] == 'invit' for r in selected) == 384, 'Wrong INViT count')
    for n in (50, 100, 200):
        rows = [r for r in selected if r['source'] == 'joshi' and int(r['nodes']) == n]
        require({r['source_file'] for r in rows} == {f'data/tsp/tsp{n}_test_concorde.txt'}, 'Wrong Joshi source')
        require(sorted(int(r['source_line']) for r in rows) == list(range(1, 257)), 'Joshi identity selection changed')
    for dist in ('clustered1', 'explosion', 'implosion'):
        source = f'data/data_farm/tsp/tsp100/tsp100_{dist}.txt'
        rows = [r for r in selected if r['source'] == 'invit' and r['source_file'] == source]
        require(len(rows) == 128 and sorted(int(r['source_line']) for r in rows) == list(range(1, 129)),
                'INViT identity selection changed: ' + dist)
    for row in selected:
        require(row['source'] in {'joshi', 'invit', 'tsplib'}, 'Unknown source')
        expected = 'tsplib_euc_2d' if row['source'] == 'tsplib' else 'continuous_euclidean'
        require(row['distance_convention'] == expected, 'Wrong distance convention')
        require(50 <= int(row['nodes']) <= 500, 'Out-of-scope instance size')
    for key in ('coordinate_set_sha256', 'coordinate_float32_sha256'):
        final = {r[key] for r in selected}
        require(len(final) == 1194, 'Duplicate final coordinate identity')
        require(not final & {r[key] for r in manifest if not r['project_use'].startswith('final')},
                'Final/development coordinate overlap')
    return selected


def parse_invit_reference(raw, n):
    fields = raw.decode().strip().split()
    require(len(fields) == 3, 'Invalid INViT reference row')
    tour = np.asarray([int(x) for x in fields[0].split(',')], dtype=np.int64)
    if len(tour) == n + 1:
        require(tour[-1] == tour[0], 'INViT reference is not closed')
        tour = tour[:-1]
    if np.array_equal(np.sort(tour), np.arange(1, n + 1)):
        tour = tour - 1
    validate_tour(tour, n)
    stored, seconds = float(fields[1]), float(fields[2])
    require(np.isfinite([stored, seconds]).all() and stored > 0 and seconds >= 0, 'Invalid reference metadata')
    return tour, stored, seconds


def parse_tsplib(raw, n):
    """Read node coordinates only for symmetric unconstrained EUC_2D TSP."""
    text = raw.decode('utf-8')
    require('NODE_COORD_SECTION' in text, 'Missing TSPLIB coordinates')
    header, body = text.split('NODE_COORD_SECTION', 1)
    fields = {}
    for line in header.splitlines():
        pair = line.split(':', 1) if ':' in line else line.split(None, 1)
        if len(pair) == 2:
            fields[pair[0].strip()] = pair[1].strip()
    require(fields.get('TYPE') == 'TSP' and fields.get('EDGE_WEIGHT_TYPE') == 'EUC_2D', 'Unsupported TSPLIB objective')
    require(int(fields.get('DIMENSION', 0)) == n, 'TSPLIB dimension mismatch')
    require('FIXED_EDGES_SECTION' not in text, 'Constrained TSPLIB is out of scope')
    rows = [line.split() for line in body.split('EOF', 1)[0].strip().splitlines() if line.strip()]
    require(len(rows) == n and all(len(row) == 3 for row in rows), 'Invalid TSPLIB coordinate section')
    require([int(row[0]) for row in rows] == list(range(1, n + 1)), 'TSPLIB node ordering changed')
    xy = np.asarray([[float(row[1]), float(row[2])] for row in rows], dtype=float)
    require(np.isfinite(xy).all(), 'Nonfinite TSPLIB coordinates')
    return xy


def prepare(root, manifest_path, freeze_path, output):
    """Validate freeze, then parse only the already selected final source rows."""
    begin = time.perf_counter()
    freeze = read(freeze_path)
    verify_freeze(freeze)  # This must precede any final asset or manifest access.
    require(digest(manifest_path) == freeze['manifest_sha256'], 'Historical identity manifest changed')
    with Path(manifest_path).open(encoding='utf-8', newline='') as stream:
        selected = validate_manifest(list(csv.DictReader(stream)))
    out = Path(output)
    if (out / 'completed.json').exists():
        previous = read(out / 'completed.json')
        require(previous['freeze_sha256'] == digest(freeze_path), 'Prepared freeze changed')
        require(previous['data_sha256'] == digest(out / 'instances.jsonl'), 'Prepared data changed')
        return previous
    # Hash every asset before parsing a reference or coordinate; pins author data.
    checks = {}
    for relative, expected in freeze['source_assets_sha256'].items():
        actual = digest(safe_path(root, relative))
        require(actual == expected, 'Final asset hash mismatch: ' + relative)
        checks[relative] = actual
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / 'data_opened.json', dict(at_utc=stamp(), freeze_sha256=digest(freeze_path),
        manifest_sha256=digest(manifest_path), source_assets_sha256=checks,
        status='opening_frozen_final_sources'))
    parsed, metadata = {}, {}
    for n in (50, 100, 200):
        rows = {int(r['source_line']): r for r in selected if r['source'] == 'joshi' and int(r['nodes']) == n}
        path = safe_path(root, f'data/author_received/data/tsp/tsp{n}_test_concorde.txt')
        with path.open('rb') as stream:
            for line_no, raw in enumerate(stream, 1):
                if line_no in rows:
                    row = rows[line_no]
                    require(hashlib.sha256(raw).hexdigest() == row['source_row_sha256'], 'Joshi row mismatch')
                    parsed[row['instance_id']] = parse_author(raw, n)
                if line_no >= max(rows):
                    break
    with zipfile.ZipFile(safe_path(root, 'data/raw/INViT_data.zip')) as archive:
        for distribution in ('clustered1', 'explosion', 'implosion'):
            member = f'data/data_farm/tsp/tsp100/tsp100_{distribution}.txt'
            rows = [r for r in selected if r['source'] == 'invit' and r['source_file'] == member]
            raw_file = archive.read(member)
            require(all(hashlib.sha256(raw_file).hexdigest() == r['source_file_sha256'] for r in rows), 'INViT member mismatch')
            coordinate_rows = raw_file.splitlines(keepends=True)
            reference_rows = archive.read(f'data/solution_farm/tsp100_{distribution}/Gurobi.txt').splitlines(keepends=True)
            for row in rows:
                index = int(row['source_line']) - 1
                raw, reference_raw = coordinate_rows[index], reference_rows[index]
                require(hashlib.sha256(raw).hexdigest() == row['source_row_sha256'], 'INViT row mismatch')
                xy = np.asarray([[float(v) for v in pair.split(',')] for pair in raw.decode().split()])
                tour, stored, seconds = parse_invit_reference(reference_raw, 100)
                recomputed = length(tour, distances(xy))
                require(abs(stored - recomputed) <= 1e-5 * max(1., recomputed) + 1e-6, 'INViT reference length mismatch')
                parsed[row['instance_id']] = (xy, tour)
                metadata[row['instance_id']] = dict(author_stored_length=stored, author_reference_seconds=seconds,
                    author_length_recompute_abs_error=abs(stored - recomputed), reference_row_sha256=hashlib.sha256(reference_raw).hexdigest())
    best = read(safe_path(root, 'data/raw/tsplib_best_known.json'))
    with tarfile.open(safe_path(root, 'data/raw/ALL_tsp.tar.gz'), 'r:gz') as archive:
        for row in selected:
            if row['source'] != 'tsplib':
                continue
            member = archive.getmember(row['source_file'])
            require(member.isfile(), 'TSPLIB archive member is not a regular file')
            raw = gzip.decompress(archive.extractfile(member).read())
            require(hashlib.sha256(raw).hexdigest() == row['source_row_sha256'], 'TSPLIB row mismatch')
            parsed[row['instance_id']] = (parse_tsplib(raw, int(row['nodes'])), None)
    records = []
    for row in selected:
        xy, tour = parsed[row['instance_id']]
        n = int(row['nodes'])
        require(xy.shape == (n, 2) and np.isfinite(xy).all(), 'Coordinate shape mismatch')
        require(coordinate_hash(xy) == row['coordinate_set_sha256'], 'Coordinate hash mismatch')
        require(coordinate_hash(xy, True) == row['coordinate_float32_sha256'], 'Float32 coordinate hash mismatch')
        name = Path(row['source_file']).name.removesuffix('.gz').removesuffix('.tsp')
        reference = float(best[name]) if tour is None else length(tour, distances(xy, row['distance_convention']))
        require(np.isfinite(reference) and reference > 0, 'Invalid reference length')
        group = (f'joshi/{n}' if row['source'] == 'joshi' else
                 'invit/' + Path(row['source_file']).stem.removeprefix('tsp100_') if row['source'] == 'invit' else
                 'tsplib/' + ('50-100' if n <= 100 else '101-200' if n <= 200 else '201-500'))
        records.append(dict(row, nodes=n, group=group, coords=xy.tolist(), reference_length=reference,
            reference_tour=None if tour is None else tour.tolist(), reference_metadata=metadata.get(row['instance_id'], {})))
    path = out / 'instances.jsonl'
    temp = out / 'instances.jsonl.tmp'
    with temp.open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    temp.replace(path)
    result = dict(status='completed', at_utc=stamp(), freeze_sha256=digest(freeze_path), data_sha256=digest(path),
        manifest_sha256=digest(manifest_path), original_instances=len(records), source_checks=checks,
        groups=dict(Counter(r['group'] for r in records)), reference_costs_opened_after_method_freeze=True,
        wall_seconds=time.perf_counter() - begin)
    atomic_json(out / 'completed.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'manifest', 'freeze', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.manifest, args.freeze, args.output)
    print(json.dumps(dict(status=result['status'], original_instances=result['original_instances'])))


if __name__ == '__main__':
    main()
