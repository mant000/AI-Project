"""Portable historical replay preparation and explicit training commands.

The default commands only stage or print plans. Training is never performed by
stage, plan, or preflight. Use run --execute for a deliberate future training
run, after reviewing the generated command and its prerequisites.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tarfile

REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'
REPOSITORY = 'Qwen/Qwen2.5-Coder-7B-Instruct'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def extract_checked(archive_path, destination, specification):
    assert digest(archive_path) == specification['sha256'], 'Source/input archive changed'
    destination.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            assert not member.issym() and not member.islnk(), 'No archive links permitted'
            if not member.isfile():
                continue
            target = (destination / member.name).resolve()
            assert target.is_relative_to(destination.resolve()), 'Archive escaped destination'
            assert member.name in specification['files_sha256'] and member.name not in seen
            raw = archive.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == specification['files_sha256'][member.name]
            if target.exists():
                assert target.read_bytes() == raw, 'Refuse to overwrite changed existing file'
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            seen.add(member.name)
    assert seen == set(specification['files_sha256'])


def stage(bundle, work):
    assert not (work / 'reproduction-stage.json').exists(), 'Already staged; verify existing work instead'
    work.mkdir(parents=True, exist_ok=True)
    specifications = read(bundle / 'source_and_input_archives.json')
    for name, folder in [('stage2-exact-source.tar.gz', 'stage2-code'),
                         ('historical-training-source.tar.gz', 'code'),
                         ('nonfinal-training-inputs.tar.gz', 'code')]:
        extract_checked(bundle / name, work / folder, specifications[name])
    for folder in ('checkpoints', 'tmp', 'cache', 'artifacts', 'operations'):
        (work / folder).mkdir(exist_ok=True)
    save(work / 'reproduction-stage.json', dict(status='staged_not_trained',
        source_and_input_archive_sha256={name: value['sha256'] for name, value in specifications.items()},
        source_content_unchanged=True, final_input_assets_present=False, no_training_executed=True))


def commands(work, python):
    code, stage2 = work / 'code', work / 'stage2-code'
    def argv(script, *args):
        return [str(python), str(code / 'scripts' / script), *map(str, args)]
    jobs = {
        'training-environment': dict(argv=argv('training_env.py', '--root', work),
            requires=['Python3.10, requirements-value.txt and requirements-language-base.txt installed'],
            scope='Installs pinned PEFT/bitsandbytes additions and records genuine before/after versions'),
        'stage2': dict(argv=[str(python), str(stage2 / 'scripts/stage2_train.py'),
            '--train', str(code / 'results/stage2/train/states.jsonl.gz'),
            '--val', str(code / 'results/stage2/val/states.jsonl.gz'),
            '--config', str(stage2 / 'configs/stage2_training.json'),
            '--output', str(code / 'results/stage2/training-v1'),
            '--checkpoints', str(work / 'checkpoints/stage2/training-v1')],
            requires=['CUDA GPU and pinned value-training dependencies'],
            scope='Retrain all6 Stage2 models from exact archived labels, using exact recorded training source'),
        'teacher': dict(argv=argv('core_teacher_train.py', '--root', work,
            '--data', code / 'results/teacher-v2/data', '--output', code / 'results/teacher-v2/training-v1',
            '--checkpoints', work / 'checkpoints/teacher-v2'),
            requires=['stage2 completes all6 raw checkpoints', 'CUDA GPU'],
            scope='Retrain9 dense teachers on cached original non-final labels; evaluate fixed heldout after fitting'),
        'history': dict(argv=argv('history_ablation.py', '--root', work),
            requires=['stage2 and teacher complete', 'build_training_inputs.py creates original non-final project inputs'],
            scope='Retrain6 CPU history ablations and generate fixed fresh development heldout; this is not final'),
        'qlora-pilot': dict(argv=argv('qlora_pilot.py', '--root', work),
            requires=['training-environment completed', 'fetch-qwen completed', 'CUDA GPU with BF16 and adequate memory'],
            scope='Synthetic actual optimizer/save/restore fixture; not a research training result'),
        'sft': dict(argv=argv('common_sft.py', '--root', work),
            requires=['qlora-pilot completed on this machine'],
            scope='Retrain common response-only adapter from frozen grammar corpus, seed631'),
    }
    for arm in ('terminal', 'state'):
        for seed in (701, 702, 703):
            jobs[f'grpo-{arm}-{seed}'] = dict(argv=argv('controlled_grpo.py', '--root', work, '--arm', arm, '--seed', seed),
                requires=['sft completed on this machine', 'original non-final project inputs reconstructed'],
                scope='12 frozen groups; historical frozen feedback bank retained; no seed selection')
    return jobs


def check_sources(bundle, work):
    expected = read(bundle / 'source_and_input_archives.json')
    count = 0
    for archive, folder in [('stage2-exact-source.tar.gz', 'stage2-code'),
                            ('historical-training-source.tar.gz', 'code'),
                            ('nonfinal-training-inputs.tar.gz', 'code')]:
        for name, sha in expected[archive]['files_sha256'].items():
            assert digest(work / folder / name) == sha, 'Changed archived dependency: ' + name
            count += 1
    return count


def fetch_qwen(work):
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(repo_id=REPOSITORY, revision=REVISION,
        local_dir=work / 'base-model', local_dir_use_symlinks=False,
        allow_patterns=['*.json', '*.safetensors', 'tokenizer*', '*.txt', '*.model']))
    expected = read(work / 'code/configs/qwen_weight_hashes.json')
    assert expected['repository'] == REPOSITORY and expected['revision'] == REVISION
    checked = {}
    for row in expected['safetensors']:
        path = snapshot / row['rfilename']
        assert path.stat().st_size == row['size'] and digest(path) == row['lfs']['sha256']
        checked[row['rfilename']] = row['lfs']['sha256']
    save(work / 'artifacts/qwen_download.json', dict(config=dict(repository=REPOSITORY, revision=REVISION),
        snapshot_path=str(snapshot.resolve()), files_sha256=checked,
        downloader='huggingface_hub.snapshot_download pinned revision; no trust_remote_code',
        final_inputs_read=False, training_executed=False))


def extract_models(bundle, work, archive_path):
    frozen = read(bundle / 'model_training_map.json')
    assert digest(archive_path) == frozen['archive_sha256'], 'Own model archive hash mismatch'
    with tarfile.open(archive_path, 'r:gz') as archive:
        manifest = json.load(archive.extractfile('trained_models/manifest.json'))
        assert manifest['files_sha256'] == frozen['files_sha256']
        files = dict(frozen['files_sha256'])
        files['trained_models/manifest.json'] = hashlib.sha256(
            archive.extractfile('trained_models/manifest.json').read()).hexdigest()
    extract_checked(archive_path, work, dict(sha256=frozen['archive_sha256'], files_sha256=files))
    print('Extracted hash-verified own weights/configs only; no model loaded or training performed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['stage', 'plan', 'preflight', 'run', 'fetch-qwen', 'extract-models'])
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--stage')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--model-archive', type=Path)
    args = parser.parse_args()
    bundle, work = args.bundle.resolve(), args.work.resolve()
    if args.action == 'stage':
        stage(bundle, work)
        print('Staged verified historical sources and non-final cached inputs. No training executed.')
        return
    if args.action == 'fetch-qwen':
        assert args.execute, 'Model download is explicit: add --execute (approximately15GB)'
        fetch_qwen(work)
        return
    if args.action == 'extract-models':
        assert args.model_archive is not None, '--model-archive is required'
        extract_models(bundle, work, args.model_archive)
        return
    source_count = check_sources(bundle, work)
    jobs = commands(work, args.python)
    if args.action in ('plan', 'preflight'):
        details = dict(status='source_inputs_verified_training_not_executed', checked_files=source_count,
            host_platform=platform.platform(), jobs=jobs,
            environment_variables=dict(TSP_ROOT=str(work), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            limitations=['Package/GPU numerical equivalence still requires the real future environment checks.',
                'Historical saved labels/corpus/bank are inputs; this is not end-to-end regeneration from source data.',
                'Do not source historical env.sh: it prepends the original machine environment paths.',
                'Source-only staging intentionally excludes historical successful training completion markers.'])
        save(work / 'portable-plan.json', details)
        for name, job in jobs.items():
            print(name + ': ' + shlex.join(job['argv']))
        return
    assert args.stage in jobs, 'Select a stage from plan output'
    print(shlex.join(jobs[args.stage]['argv']), flush=True)
    assert args.execute, 'Planning is the default; a deliberate training run requires --execute'
    assert os.name == 'posix', 'Historical resource/fcntl/CUDA scripts require Linux'
    env = dict(os.environ, TSP_ROOT=str(work), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               TMPDIR=str(work / 'tmp'), HF_HOME=str(work / 'cache/huggingface'))
    result = subprocess.run(jobs[args.stage]['argv'], cwd=work / 'code', env=env)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
