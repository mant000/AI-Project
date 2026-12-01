#!/usr/bin/env python3
"""Build the exact frozen LKH binary from pinned public source (Linux x86_64).

Usage: python bootstrap_lkh.py --code /path/to/project/implementation --root /new/runtime
--code may also be the repository root. --root must not exist; run this before
restoring other runtime assets. No original LKH binary or final data is needed.
The verified source is downloaded from its fixed upstream commit, or supplied
with --source-archive for offline use. Only the 168 pinned source files are read.

This deliberately requires the recorded Ubuntu 22.04 compiler toolchain. A
different build is never accepted, even if it is functionally equivalent. The
script neither installs system packages nor distributes a third-party binary.
After success, the project's setup_references.py can install the pinned LEHD
assets while reusing this verified LKH binary. See operations/lkh-bootstrap-v1
for the toolchain preflight, source manifest, recipe, build log and result.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request


EXPECTED_BINARY_SHA256 = '230a41fe831568aeafd1d6938435038d0eb19591260a154408fad5eea9ddecef'
CANONICAL_SOURCE = '/root/autodl-tmp/tsp-state-value/external/lkh3'
COMMIT = '9a51de3161f2746e969f7a2e33220f637da64e54'
ARCHIVE_SHA256 = '16b4b385704f3860a40d1062231a57606e18bf5f4509da1f91c1e77505a651ca'
ARCHIVE_URL = 'https://codeload.github.com/cerebis/LKH3/tar.gz/' + COMMIT
CONFIG_SHA256 = {
    'reference_assets.json': '32a670a8e89ec395fbbc657187d6d74aa2e4329a293ef24494432c9fbba63930',
    'reference_asset_hashes.json': '440ed1749fd2309b1cf90487ce37d6a32b8cdb7cc312da674777282bb1eccfc5',
}
TOOLCHAIN_SHA256 = {
    'gcc': 'fb60c5945ce785d0cb2ef0303dac5249f25bd0d0324317a0734aae6aa24f609b',
    'as': '872a63e4dfcff03ceb2cb066d003753e6874c5be70db0cbb907163af702156c7',
    'ld': '1d472aeb173c66e444275c40de1cbe861fd84c1c4e1f5fa75e232e9321235ec3',
    'make': '92f646030615cd98490a68a94c0aefd87b552be3158b941c02e43b0bfdb576db',
    'cc1': '4b9032a9dd31a397a8414829ce39bc127b5eedd6218772e3cae11cf85a0f7d8a',
    'crt1.o': '5cfb30db1d2c92a9a818f6c015ad7fcd6519afaa1b88148e831504fe6e299479',
    'Scrt1.o': '9438d15c4bac893a0e3aad2c2c86ccbceb59d5872bd07101949f237ee1c92a8b',
    'crti.o': '077ccb6c68db1794da3ee262c4a16a3c6f8e902845dd0829110ad4b7065e5aa3',
    'crtn.o': 'a2266079f95b84ccc2162ebbf279bcd78858a748aa1882e0bdb912316c76a58f',
    'crtbeginS.o': 'f602d09aa4a6a940a1cec079c2623f4b2b79662bb0e243ebd1d24dd55267b371',
    'crtendS.o': 'f34653883235cda7eda4991fd030df0de8295cdb4c0c233677ae5338d6e36312',
    'libgcc.a': '881a1422df348396646d3cbee3d8edf2cd8909f51295ff821ce16cb949029883',
    'libgcc_s.so': '69a56a9993b7729b29b274e65016031c81f2397f176ed5ad44d59bd50425e0bd',
}
TOOLCHAIN_PACKAGES = {
    'binutils': '2.38-4ubuntu2.3', 'binutils-x86-64-linux-gnu': '2.38-4ubuntu2.3',
    'gcc-11': '11.4.0-1ubuntu1~22.04', 'cpp-11': '11.4.0-1ubuntu1~22.04',
    'gcc-11-base': '11.4.0-1ubuntu1~22.04', 'libgcc-11-dev': '11.4.0-1ubuntu1~22.04',
    'libc6': '2.35-0ubuntu3.4', 'libc6-dev': '2.35-0ubuntu3.4',
    'libc-dev-bin': '2.35-0ubuntu3.4', 'libgcc-s1': '12.3.0-1ubuntu1~22.04',
    'linux-libc-dev': '5.15.0-88.98', 'make': '4.3-4.1build1',
}
BUILD_ENV = {'PATH': '/usr/bin:/bin', 'LANG': 'C', 'LC_ALL': 'C'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def command(argv):
    return subprocess.run(argv, env=BUILD_ENV, check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


def load_manifest(code):
    candidates = [p for p in (code, code / 'implementation')
                  if (p / 'configs/reference_asset_hashes.json').is_file()]
    require(len(candidates) == 1, '--code must identify the fixed project or implementation source root')
    code = candidates[0]
    records = {}
    for name, expected in CONFIG_SHA256.items():
        path = code / 'configs' / name
        require(sha256(path) == expected, 'Pinned project configuration differs: ' + str(path))
        records[name] = json.loads(path.read_text(encoding='utf-8'))
    cfg, manifest = records['reference_assets.json'], records['reference_asset_hashes.json']
    require(cfg['lkh']['mirror_commit'] == manifest['lkh_mirror_commit'] == COMMIT,
            'Unexpected LKH source revision')
    require(manifest['lkh_mirror_archive_sha256'] == ARCHIVE_SHA256 and
            manifest['lkh_binary_sha256'] == EXPECTED_BINARY_SHA256, 'Unexpected frozen LKH identity')
    pinned = {item['path']: item['sha256'] for item in manifest['lkh_source']}
    require(len(pinned) == len(manifest['lkh_source']) == 168, 'Incomplete or duplicate source manifest')
    for name in pinned:
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and '..' not in relative.parts and
                (name in ('Makefile', 'README.txt') or name.startswith('SRC/')),
                'Unsafe source manifest path: ' + name)
    return code, pinned


def preflight(out):
    observed, mismatches = {}, []
    for name, expected in TOOLCHAIN_SHA256.items():
        try:
            if name in ('gcc', 'as', 'ld', 'make'):
                path = Path('/usr/bin') / name
            elif name == 'cc1':
                path = Path(command(['/usr/bin/gcc', '-print-prog-name=cc1']))
            else:
                path = Path(command(['/usr/bin/gcc', '-print-file-name=' + name]))
            path = path.resolve(strict=True)
            observed[name] = {'path': str(path), 'sha256': sha256(path)}
            if name in ('gcc', 'as', 'ld', 'make'):
                observed[name]['version'] = command([str(path), '--version']).splitlines()[0]
            if observed[name]['sha256'] != expected:
                mismatches.append(name)
        except (OSError, subprocess.SubprocessError) as exc:
            observed[name] = {'error': str(exc)}
            mismatches.append(name)
    packages = {}
    for name, expected in TOOLCHAIN_PACKAGES.items():
        try:
            packages[name] = command(['/usr/bin/dpkg-query', '-W', '-f=${Version}', name])
            if packages[name] != expected:
                mismatches.append('package:' + name)
        except (OSError, subprocess.SubprocessError) as exc:
            packages[name] = str(exc)
            mismatches.append('package:' + name)
    report = {'actual': observed, 'expected_sha256': TOOLCHAIN_SHA256,
              'package_versions': packages, 'expected_package_versions': TOOLCHAIN_PACKAGES,
              'platform': platform.platform(), 'mismatches': mismatches}
    save(out / 'toolchain.json', report)
    require(not mismatches, 'Exact LKH toolchain preflight failed for ' + ', '.join(mismatches) +
            '. Use the recorded Ubuntu 22.04 x86_64 package versions in toolchain.json; '
            'no alternative binary or hash will be accepted. No system packages were changed.')
    return report


def get_archive(path, supplied):
    if supplied:
        require(sha256(supplied) == ARCHIVE_SHA256, '--source-archive SHA256 mismatch')
        shutil.copyfile(supplied, path)
    else:
        request = urllib.request.Request(ARCHIVE_URL, headers={'User-Agent': 'pinned-lkh-reproduction/1'})
        with urllib.request.urlopen(request, timeout=60) as response, path.open('xb') as stream:
            total = 0
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                require(total <= 100 * 1024 * 1024, 'Source archive exceeded the 100 MiB limit')
                stream.write(block)
    require(sha256(path) == ARCHIVE_SHA256, 'Downloaded LKH source SHA256 mismatch; build refused')


def unpack_pinned(archive, clone, pinned):
    seen = set()
    with tarfile.open(archive, 'r:gz') as bundle:
        for member in bundle:
            parts = PurePosixPath(member.name).parts
            if len(parts) < 2:
                continue
            relative = PurePosixPath(*parts[1:])
            name = relative.as_posix()
            if name not in pinned:
                continue
            require(parts[0] == 'LKH3-' + COMMIT and member.isfile() and
                    not member.issym() and not member.islnk() and
                    '..' not in relative.parts and not relative.is_absolute() and name not in seen,
                    'Unsafe or duplicate selected archive member: ' + member.name)
            require(member.size <= 8 * 1024 * 1024, 'Oversized source file: ' + name)
            data = bundle.extractfile(member).read()
            require(hashlib.sha256(data).hexdigest() == pinned[name], 'Source SHA256 mismatch: ' + name)
            path = clone / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            seen.add(name)
    require(seen == set(pinned), 'Source archive is missing pinned files: ' + ', '.join(sorted(set(pinned) - seen)))


def build(args, root, out):
    code, pinned = load_manifest(args.code.resolve())
    require(platform.system() == 'Linux' and platform.machine() == 'x86_64',
            'Exact reproduction requires Linux x86_64 with the recorded Ubuntu 22.04 toolchain')
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    require(cpu in allowed, '--cpu is outside this process CPU affinity')
    os.sched_setaffinity(0, {cpu})
    os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    preflight(out)
    external = root / 'external'
    external.mkdir()
    archive = external / 'lkh-source.tar.gz'
    get_archive(archive, args.source_archive)
    clone = out / 'source'
    clone.mkdir()
    unpack_pinned(archive, clone, pinned)
    macro_hits = []
    for name in pinned:
        for number, line in enumerate((clone / name).read_text(errors='replace').splitlines(), 1):
            if re.search(r'__DATE__|__TIME__|__TIMESTAMP__|__FILE__|frandom-seed|/dev/urandom', line):
                macro_hits.append({'file': name, 'line': number, 'text': line})
    require(not macro_hits, 'Unexpected build-time macro; pinned build refused')
    flag = '-fdebug-prefix-map=' + str(clone) + '=' + CANONICAL_SOURCE
    argv = ['/usr/bin/make', '-j1', 'CC=gcc ' + flag]
    recipe = {'at_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': sha256(__file__),
              'code': str(code), 'config_sha256': CONFIG_SHA256, 'source_url': ARCHIVE_URL,
              'source_archive_sha256': ARCHIVE_SHA256, 'source_files_sha256': pinned,
              'expected_binary_sha256': EXPECTED_BINARY_SHA256, 'canonical_source': CANONICAL_SOURCE,
              'command': argv, 'cwd': str(clone), 'build_environment': BUILD_ENV,
              'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'niceness': os.getpriority(os.PRIO_PROCESS, 0), 'macro_hits': macro_hits,
              'original_binary_required': False, 'final_inputs_or_results_read': False,
              'toolchain_receipt_sha256': sha256(out / 'toolchain.json')}
    save(out / 'recipe.json', recipe)
    start = time.perf_counter()
    with (out / 'build.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(argv, cwd=clone, env=BUILD_ENV, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            process.wait(timeout=900)
        except BaseException:
            # Stop only this new process group, never another build or evaluation.
            import signal
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    elapsed = time.perf_counter() - start
    binary = clone / 'LKH'
    built_hash = sha256(binary) if binary.is_file() else None
    build_result = {'returncode': process.returncode, 'build_wall_seconds': elapsed,
                    'binary_sha256': built_hash, 'expected_binary_sha256': EXPECTED_BINARY_SHA256,
                    'binary_bytes': binary.stat().st_size if binary.is_file() else None,
                    'build_log_sha256': sha256(out / 'build.log')}
    save(out / 'build_result.json', build_result)
    require(process.returncode == 0, 'LKH compilation failed; see build.log. No binary was installed.')
    require(built_hash == EXPECTED_BINARY_SHA256,
            'LKH binary hash differs from the frozen binary: ' + str(built_hash) +
            '. No binary was installed; a different hash is never accepted.')
    require(all(sha256(clone / name) == expected for name, expected in pinned.items()),
            'Pinned source changed during build')
    load_manifest(code)
    install = external / 'lkh3'
    install.mkdir()
    for name in list(pinned) + ['LKH']:
        dst = install / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(clone / name, dst)
    (install / 'LKH').chmod(0o755)
    require(sha256(install / 'LKH') == EXPECTED_BINARY_SHA256, 'Installed binary hash mismatch')
    require(all(sha256(install / name) == expected for name, expected in pinned.items()),
            'Installed source hash mismatch')
    meta = root / 'operations/reference-assets'
    meta.mkdir()
    save(meta / 'lkh.json', {'status': 'completed', 'at_utc': datetime.now(timezone.utc).isoformat(),
         'lkh_binary': str(install / 'LKH'), 'lkh_binary_sha256': EXPECTED_BINARY_SHA256,
         'lkh_mirror_commit': COMMIT, 'source_matches_frozen_manifest': True,
         'source_manifest_sha256': CONFIG_SHA256['reference_asset_hashes.json'],
         'bootstrap_recipe_sha256': sha256(out / 'recipe.json'), 'source_sha256': sha256(__file__)})
    result = {'status': 'passed_byte_identical', **build_result, 'installed_binary': str(install / 'LKH'),
              'source_files': len(pinned), 'original_binary_required': False,
              'final_inputs_or_results_read': False, 'recipe_sha256': sha256(out / 'recipe.json'),
              'metadata_sha256': sha256(meta / 'lkh.json')}
    save(out / 'result.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True, help='New runtime directory; must not exist')
    parser.add_argument('--source-archive', type=Path, help='Optional exact pinned source tar.gz for offline use')
    parser.add_argument('--cpu', type=int, help='Single allowed CPU; defaults to the first allowed CPU')
    args = parser.parse_args()
    root, code = args.root.resolve(), args.code.resolve()
    out = None
    try:
        require(not root.exists(), '--root already exists; use a new runtime. Existing state is never overwritten.')
        require(not root.is_relative_to(code) and not code.is_relative_to(root),
                '--root and --code must be separate, non-nested directories')
        require(re.fullmatch(r'/[A-Za-z0-9_./-]+', str(root)) is not None,
                '--root must be an absolute Linux path using only ASCII letters, digits, /, _, ., and -')
        root.mkdir(parents=True, exist_ok=False)
        out = root / 'operations/lkh-bootstrap-v1'
        out.mkdir(parents=True)
        build(args, root, out)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        failure = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc),
                   'at_utc': datetime.now(timezone.utc).isoformat(),
                   'no_alternative_binary_accepted': True, 'final_inputs_or_results_read': False}
        if out is not None:
            save(out / 'failure.json', failure)
        print(json.dumps(failure, indent=2), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
