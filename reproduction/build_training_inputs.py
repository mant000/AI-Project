"""Recreate the historical non-final normalized file from two author train files.

Unlike historical build_manifest.py, this entry never opens author test,
INViT or TSPLIB files. It reproduces only the original project train/development
normalization. No solver, training, or final evaluation is executed here.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

EXPECTED_NORMALIZED = '43be012d1ec09a869b5071b10def2f90a1d55a1784f5ca819ddbdafb3fbab32f'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--author-root', type=Path, required=True,
                        help='Directory containing data/tsp/tsp50_train_concorde.txt and tsp100_train_concorde.txt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    identities = json.loads((bundle / 'source_and_input_archives.json').read_text())
    pinned = identities['historical-training-source.tar.gz']['files_sha256']
    for relative in ('src/tsp_value/data.py', 'configs/joshi_received_files.json', 'configs/data_split_policy.json'):
        assert digest(args.code / relative) == pinned[relative], 'Historical normalization dependency changed'
    expected = json.loads((args.code / 'configs/joshi_received_files.json').read_text())['files']
    policy = json.loads((args.code / 'configs/data_split_policy.json').read_text())['pools_per_size']
    sources = {n: args.author_root / f'data/tsp/tsp{n}_train_concorde.txt' for n in (50, 100)}
    if not args.execute:
        print(json.dumps(dict(action='plan_only_no_source_data_read', expected_normalized_sha256=EXPECTED_NORMALIZED,
            inputs=[dict(path=str(path), sha256=expected[f'data/tsp/tsp{n}_train_concorde.txt']['sha256'])
                    for n, path in sources.items()], output=str(args.output)), indent=2))
        return
    assert not args.output.exists(), 'Refuse to overwrite an existing normalized input'
    for n, path in sources.items():
        assert digest(path) == expected[f'data/tsp/tsp{n}_train_concorde.txt']['sha256']
    spec = importlib.util.spec_from_file_location('historical_data', args.code / 'src/tsp_value/data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.partial.jsonl')
    counts = {}
    with temporary.open('w', encoding='utf-8', newline='\n') as out:
        for n, path in sources.items():
            upper = max(end for start, end in policy.values())
            with path.open('rb') as stream:
                for line in range(1, upper + 1):
                    raw = stream.readline()
                    pool = next((name for name, (start, end) in policy.items() if start <= line <= end), None)
                    if pool is None:
                        continue
                    assert pool in ('value_train', 'value_val', 'discovery', 'program_select', 'program_dev_eval')
                    coords, tour = module.parse_author(raw, n)
                    item = dict(instance_id=f'joshi:{path.name}:{line}', nodes=n, project_use=pool,
                        source_line=line, coordinate_set_sha256=module.coordinate_hash(coords), coords=coords.tolist(),
                        reference_tour=tour.tolist(), reference_length=module.length(tour, module.distances(coords)))
                    out.write(json.dumps(item) + '\n')
                    counts[pool] = counts.get(pool, 0) + 1
    assert digest(temporary) == EXPECTED_NORMALIZED, 'Normalized bytes differ from the recorded historical input'
    temporary.replace(args.output)
    print(json.dumps(dict(status='passed', sha256=EXPECTED_NORMALIZED, counts=counts,
                         final_sources_opened=False, training_executed=False)))


if __name__ == '__main__':
    main()
