"""Allocate fresh author-train rows for the final common-pool study.

Only the two training files are opened. Legacy final identities are used as
hash-only exclusions; their coordinates, reference costs and tours are not read.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from tsp.data import coordinate_hash, distances, length, parse_author


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    manifest = CODE / 'configs/final_reserved_manifest.csv'
    source_meta = CODE / 'configs/final_source_files.json'
    frozen = {'config_sha256': sha(a.config), 'legacy_manifest_sha256': sha(manifest),
              'source_metadata_sha256': sha(source_meta), 'source_sha256': sha(__file__)}
    if (a.output / 'completed.json').exists():
        done = json.loads((a.output / 'completed.json').read_text())
        assert done['provenance'] == frozen, 'Preparation provenance changed'
        for name, expected in done['output_sha256'].items():
            assert sha(a.output / name) == expected
        print('Existing input allocation verified; no sources reopened.')
        return
    a.output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(manifest.open(newline='')))
    excluded_ids = {r['instance_id'] for r in rows}
    excluded64 = {r['coordinate_set_sha256'] for r in rows}
    excluded32 = {r['coordinate_float32_sha256'] for r in rows}
    sources = json.loads(source_meta.read_text())['files']
    pools = {role: [] for role in cfg['source_roles_per_size']}
    selected_ids, selected64, selected32 = set(), set(), set()
    observed_files = {}
    begin = time.perf_counter()
    for n in (50, 100):
        relative = f'data/tsp/tsp{n}_train_concorde.txt'
        source = a.root / 'data/author_received' / relative
        expected = sources[relative]
        assert source.stat().st_size == expected['bytes']
        actual_hash = sha(source)
        assert actual_hash == expected['sha256'], source
        observed_files[relative] = {'sha256': actual_hash, 'bytes': source.stat().st_size}
        last = max(hi for lo, hi in cfg['source_roles_per_size'].values())
        with source.open('rb') as f:
            for line_number, raw in enumerate(f, 1):
                if line_number > last:
                    break
                roles = [role for role, (lo, hi) in cfg['source_roles_per_size'].items()
                         if lo <= line_number <= hi]
                if not roles:
                    continue
                assert len(roles) == 1, 'Role ranges overlap'
                coords, tour = parse_author(raw, n)
                identity = f'joshi:tsp{n}_train_concorde.txt:{line_number}'
                h64, h32 = coordinate_hash(coords), coordinate_hash(coords, True)
                assert identity not in excluded_ids | selected_ids, identity
                assert h64 not in excluded64 | selected64, identity
                assert h32 not in excluded32 | selected32, identity
                selected_ids.add(identity); selected64.add(h64); selected32.add(h32)
                pools[roles[0]].append(dict(
                    instance_id=identity, nodes=n, project_use=roles[0], original_split='train',
                    coords=coords.tolist(), reference_tour=tour.tolist(),
                    reference_length=length(tour, distances(coords)),
                    reference_solution='Supplied author tour; not certified continuous optimum',
                    distance_convention='continuous_euclidean', source_file=relative,
                    source_file_sha256=actual_hash, source_line=line_number,
                    source_row_sha256=hashlib.sha256(raw).hexdigest(),
                    coordinate_set_sha256=h64, coordinate_float32_sha256=h32))
    outputs = {}
    for role, rr in pools.items():
        lo, hi = cfg['source_roles_per_size'][role]
        assert len(rr) == 2 * (hi - lo + 1)
        assert all(sum(r['nodes'] == n for r in rr) == hi - lo + 1 for n in (50, 100))
        name = f'{role}_instances.json'
        write(a.output / name, rr)
        outputs[name] = sha(a.output / name)
    write(a.output / 'completed.json', dict(
        status='passed', provenance=frozen, original_instances=len(selected_ids),
        by_role={k: len(v) for k, v in pools.items()}, source_files_verified=observed_files,
        legacy_identities_excluded=len(excluded_ids), exact_and_float32_overlap=False,
        roles_disjoint=True, final_opened=False, output_sha256=outputs,
        wall_seconds=time.perf_counter() - begin))
    print(json.dumps({'status': 'passed', 'by_role': {k: len(v) for k, v in pools.items()},
                      'final_opened': False}), flush=True)


if __name__ == '__main__':
    main()
