#!/usr/bin/env python3
"""Acquire the six original frozen final-source files, never run an evaluator.

plan/verify are offline. probe reads only one-byte HTTP ranges and the <=64 KiB
official TSPLIB reference page. fetch/import-joshi require --execute. Joshi's
5.84 GB original container has no previously verified whole-container hash;
only its three complete test members can satisfy the original final freeze.
All coordinate files are opaque bytes here. No tour quality or method is read.
"""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


FREEZE_SHA256 = 'f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'
CONFIG_HASHES = {
    'configs/sources.json': '0ffec2e664da0b688c39f41d0dee8fd91867e7254c089fdde366ed7c41ade1b2',
    'configs/final_source_files.json': 'e5f70f84f68cd24adb1ec32e2cf15a8b52a12e5938803ab0fb286c3ff585b26d',
    'configs/final_reserved_manifest.csv': '75b98081bfe6dece9325ac63032e98a2d71ca8a714486c7625ebbfb9fe606f3b',
}
BEST_URL = 'https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html'
JOSHI_BYTES = 5842160744
PART_SIZE = 8 * 1024 ** 2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path, limit=None):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        remaining = limit
        while remaining is None or remaining > 0:
            chunk = stream.read(PART_SIZE if remaining is None else min(PART_SIZE, remaining))
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    require(remaining in (None, 0), 'Truncated hashed prefix')
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def destination(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), 'Destination escapes root')
    return path


def official_url(url):
    value = urlparse(url)
    host = (value.hostname or '').lower()
    allowed = (host in {'drive.google.com', 'drive.usercontent.google.com',
                       'comopt.ifi.uni-heidelberg.de'} or host.endswith('.googleusercontent.com'))
    require(value.scheme == 'https' and allowed and not value.username and not value.password,
            'Only the declared official HTTPS download hosts are permitted')
    return url


class OfficialRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        official_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(url, headers=None):
    # No cookie jar, credentials, custom authentication, or third-party mirrors.
    req = Request(official_url(url), headers={'User-Agent': 'TSP-Reproduction/1.0',
                                            'Accept-Encoding': 'identity', **(headers or {})})
    return build_opener(OfficialRedirects()).open(req, timeout=30)


def specifications(code, freeze_path):
    code = Path(code).resolve()
    if not (code / 'configs').is_dir() and (code / 'implementation/configs').is_dir():
        code = code / 'implementation'
    require(digest(freeze_path) == FREEZE_SHA256, 'Not the original final method freeze')
    for relative, sha in CONFIG_HASHES.items():
        require(digest(code / relative) == sha, 'Frozen input metadata changed: ' + relative)
    frozen = read(freeze_path)['source_assets_sha256']
    sources = read(code / 'configs/sources.json')
    received = read(code / 'configs/final_source_files.json')['files']
    specs = []
    for n in (50, 100, 200):
        member = f'data/tsp/tsp{n}_test_concorde.txt'
        name = 'data/author_received/' + member
        specs.append(dict(group='joshi', target=name, bytes=received[member]['bytes'],
                          sha256=received[member]['sha256'], archive_member=member,
                          official_release_url=sources['joshi']['url']))
    for group, name, size in [('invit', 'INViT_data.zip', 163193312),
                              ('tsplib', 'ALL_tsp.tar.gz', 2024677),
                              ('best', 'tsplib_best_known.json', 812)]:
        target = 'data/raw/' + name
        specs.append(dict(group=group, target=target, bytes=size, sha256=frozen[target],
                          official_release_url=BEST_URL if group == 'best' else sources[group]['url']))
    require({s['target']: s['sha256'] for s in specs} == frozen,
            'Acquisition inventory must equal all six original frozen inputs')
    with (code / 'configs/final_reserved_manifest.csv').open(encoding='utf-8', newline='') as stream:
        selected = [r for r in csv.DictReader(stream) if r['source'] == 'tsplib'
                    and r['project_use'].startswith('final')]
    names = [Path(r['source_file']).name.removesuffix('.gz').removesuffix('.tsp') for r in selected]
    require(len(names) == len(set(names)) == 42, 'TSPLIB metadata identities changed')
    return specs, names, sources


def matches(path, spec):
    return (path.is_file() and path.stat().st_size == spec['bytes']
            and digest(path) == spec['sha256'])


def verified_install(source, target, spec):
    """Publish only exact whole-file bytes; never replace a conflicting target."""
    require(matches(source, spec), 'Whole-file hash/size mismatch: ' + spec['target'])
    if target.exists():
        require(matches(target, spec), 'Refusing to overwrite a conflicting final input')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.installing')
    require(not temporary.exists(), 'Unfinished installation exists; retain it and inspect before retrying')
    with source.open('rb') as src, temporary.open('xb') as dst:
        shutil.copyfileobj(src, dst, PART_SIZE)
        dst.flush()
        os.fsync(dst.fileno())
    require(matches(temporary, spec), 'Installed copy changed')
    temporary.replace(target)


def acquire_lock(root):
    """Kernel lock releases on process death; no stale lock-file deletion."""
    path = destination(root, 'operations/final-input-acquisition/run.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    try:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def restore_partial(part, side, identity):
    """Discard only an uncommitted tail after validating the committed prefix."""
    if not part.exists():
        require(not side.exists(), 'Partial receipt exists without its bytes')
        return 0
    require(side.exists(), 'Partial bytes have no immutable download identity')
    record = read(side)
    require(record['identity'] == identity, 'Download source/freeze/size changed during resume')
    size = record['committed_bytes']
    require(0 <= size <= part.stat().st_size <= identity['bytes'], 'Invalid partial size')
    require(digest(part, size) == record['prefix_sha256'], 'Committed partial bytes changed')
    if part.stat().st_size != size:
        with part.open('r+b') as stream:
            stream.truncate(size)
    return size


def download(url, target, size, expected_sha=None):
    """Resume a single bounded stream; validate exact Range before appending."""
    target = Path(target)
    identity = dict(url=official_url(url), bytes=size, sha256=expected_sha, freeze_sha256=FREEZE_SHA256)
    receipt = target.with_suffix(target.suffix + '.download.json')
    if target.exists():
        sha = digest(target)
        require(target.stat().st_size == size and (expected_sha is None or sha == expected_sha),
                'Existing downloaded file differs')
        if expected_sha is None:
            previous = read(receipt)
            require(previous['identity'] == identity and previous['sha256'] == sha,
                    'Unpinned container needs its original acquisition receipt; use --joshi-archive to import')
        return dict(path=str(target), bytes=size, sha256=sha, reused=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + '.part')
    side = part.with_suffix(part.suffix + '.json')
    offset = restore_partial(part, side, identity)
    require(shutil.disk_usage(target.parent).free > size - offset + 64 * 1024 ** 2,
            'Insufficient space for remaining download and final test members')
    hasher = hashlib.sha256()
    if offset:
        with part.open('rb') as stream:
            for block in iter(lambda: stream.read(PART_SIZE), b''):
                hasher.update(block)
    start = time.perf_counter()
    if offset < size:
        with request(url, {'Range': f'bytes={offset}-{size - 1}'}) as response:
            content_range = response.headers.get('Content-Range')
            require(response.status == 206 and content_range == f'bytes {offset}-{size - 1}/{size}',
                    'Server ignored/mismatched Range; no bytes appended')
            require('text/html' not in response.headers.get('Content-Type', '').lower(), 'Received HTML, not source bytes')
            with part.open('ab' if part.exists() else 'xb') as stream:
                atomic_json(side, dict(identity=identity, committed_bytes=offset, prefix_sha256=hasher.hexdigest()))
                while offset < size:
                    data = response.read(min(PART_SIZE, size - offset))
                    require(bool(data), 'Source response ended early; rerun to resume committed bytes')
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    hasher.update(data)
                    offset += len(data)
                    atomic_json(side, dict(identity=identity, committed_bytes=offset, prefix_sha256=hasher.hexdigest()))
                require(response.read(1) == b'', 'Source response exceeded the declared byte size')
    sha = hasher.hexdigest()
    require(expected_sha is None or sha == expected_sha, 'Downloaded whole-file SHA256 differs from original freeze')
    record = dict(identity=identity, at_utc=stamp(), bytes=size, sha256=sha,
                  predeclared_container_sha256_verified=expected_sha is not None,
                  wall_seconds=time.perf_counter() - start)
    atomic_json(receipt, record)
    part.replace(target)
    return dict(path=str(target), **record)


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def build_best(page, names):
    parser = TextOnly()
    parser.feed(page.decode('utf-8'))
    text = '\n'.join(parser.parts)
    values = {}
    for name in names:
        found = re.findall(r'(?<![A-Za-z0-9])' + re.escape(name) + r'\s*:\s*(\d+)\b', text)
        require(len(found) == 1, 'Official page does not give one value for fixed identity: ' + name)
        values[name] = int(found[0])
    # Preserve the pre-final Windows-generated file exactly: manifest order,
    # indent=2, CRLF, no trailing newline. New native-platform dumps would differ.
    return json.dumps(values, indent=2).replace('\n', '\r\n').encode('utf-8')


def small_best_page():
    with request(BEST_URL) as response:
        data = response.read(65537)
    require(len(data) <= 65536, 'Official reference page exceeds 64 KiB limit')
    return data


def extract_joshi(archive_path, root, specs):
    selected = {s['archive_member']: s for s in specs if s['group'] == 'joshi'}
    staging = destination(root, 'operations/final-input-acquisition/joshi-members')
    staging.mkdir(parents=True, exist_ok=True)
    found = set()
    with gzip.open(archive_path, 'rb') as gz:
        with tarfile.open(fileobj=gz, mode='r|') as archive:
            for member in archive:
                name = member.name.removeprefix('./')
                if name not in selected:
                    continue
                spec = selected[name]
                require(name not in found and member.isfile() and member.size == spec['bytes'],
                        'Duplicate, non-regular, or wrong-sized Joshi test member')
                temporary = staging / Path(name).name
                if temporary.exists():
                    require(matches(temporary, spec), 'Existing staged Joshi member conflicts')
                else:
                    scratch = temporary.with_suffix(temporary.suffix + '.member-part')
                    with archive.extractfile(member) as src, scratch.open('wb') as dst:
                        shutil.copyfileobj(src, dst, PART_SIZE)
                    require(matches(scratch, spec), 'Original author test member differs from frozen complete-file hash')
                    scratch.replace(temporary)
                found.add(name)
        # Force gzip's complete stream/CRC check even after the tar EOF marker.
        while gz.read(PART_SIZE):
            pass
    require(found == set(selected), 'Author archive omits a required complete test member')
    for name, spec in selected.items():
        verified_install(staging / Path(name).name, destination(root, spec['target']), spec)
    return dict(gzip_crc_verified=True, complete_test_files_verified=3,
                original_archive_sha256_is_new_receipt_not_predeclared=True)


def drive_endpoint(group):
    file_id = {'joshi': '152mpCze-v4d0m9kdsCeVkLdHFkjeDeF5',
               'invit': '1meYCOULaX_ckosg46Bv1rK8f5sbxMHHV'}[group]
    return f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'


def execute(args):
    specs, names, sources = specifications(args.code, args.freeze)
    groups = set(args.select or ['joshi', 'invit', 'tsplib', 'best'])
    selected = [s for s in specs if s['group'] in groups]
    report = dict(status='planned', action=args.action, at_utc=stamp(),
                  script_sha256=digest(__file__), freeze_sha256=FREEZE_SHA256,
                  metadata_sha256=CONFIG_HASHES, selected_inputs=selected,
                  full_inventory=specs, geometry_parsed=False, evaluator_executed=False,
                  training_executed=False, final_quality_read=False,
                  joshi_container=dict(url=drive_endpoint('joshi'), bytes=JOSHI_BYTES,
                      predeclared_sha256=None, reason='Original archive never fully verified; received 7z was a repack'),
                  records=[])
    require(not args.output.exists(), 'Use a new receipt path; never replace prior attempt evidence')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        if args.action in {'fetch', 'import-joshi'}:
            require(args.execute, 'A byte acquisition action requires --execute')
            lock = acquire_lock(args.root)
        if args.action == 'plan':
            pass
        elif args.action == 'verify':
            for spec in selected:
                path = destination(args.root, spec['target'])
                ok = matches(path, spec)
                report['records'].append(dict(target=spec['target'], verified=ok))
            require(all(r['verified'] for r in report['records']), 'One or more complete frozen inputs are absent/different')
            report['status'] = 'all_selected_frozen_inputs_verified'
        elif args.action == 'probe':
            for group in sorted(groups - {'best'}):
                url = drive_endpoint(group) if group in {'joshi', 'invit'} else sources[group]['url']
                try:
                    with request(url, {'Range': 'bytes=0-0'}) as response:
                        row = dict(group=group, status=response.status,
                                   content_range=response.headers.get('Content-Range'),
                                   content_length=response.headers.get('Content-Length'),
                                   content_type=response.headers.get('Content-Type'),
                                   final_host=urlparse(response.url).hostname)
                        expected_size = JOSHI_BYTES if group == 'joshi' else next(s['bytes'] for s in specs if s['group'] == group)
                        row['exact_one_byte_range'] = (response.status == 206 and
                            row['content_range'] == f'bytes 0-0/{expected_size}')
                        row['body_bytes_read'] = len(response.read(1)) if row['exact_one_byte_range'] else 0
                except Exception as exc:
                    row = dict(group=group, error_type=type(exc).__name__,
                               http_status=exc.code if isinstance(exc, HTTPError) else None,
                               body_bytes_read=0, exact_one_byte_range=False)
                report['records'].append(row)
            if 'best' in groups:
                try:
                    page = small_best_page()
                    result = build_best(page, names)
                    spec = next(s for s in specs if s['group'] == 'best')
                    report['records'].append(dict(group='best', source_page_bytes=len(page),
                        source_page_sha256=hashlib.sha256(page).hexdigest(),
                        derived_bytes=len(result), derived_sha256=hashlib.sha256(result).hexdigest(),
                        frozen_hash_matches=(len(result) == spec['bytes'] and hashlib.sha256(result).hexdigest() == spec['sha256'])))
                except Exception as exc:
                    report['records'].append(dict(group='best', error_type=type(exc).__name__, frozen_hash_matches=False))
            report['status'] = 'small_probe_completed_not_a_full_download_acceptance'
        elif args.action == 'import-joshi':
            require(args.execute and args.joshi_directory, 'import-joshi needs --execute and --joshi-directory (containing data/tsp)')
            for spec in specs:
                if spec['group'] == 'joshi':
                    source = destination(args.joshi_directory, spec['archive_member'])
                    verified_install(source, destination(args.root, spec['target']), spec)
                    report['records'].append(dict(target=spec['target'], verified=True, origin='explicit_local_import_not_fresh_official_download'))
            report['status'] = 'three_complete_imported_test_files_verified'
        elif args.action == 'fetch':
            require(args.execute, 'fetch is a large-download action; add --execute deliberately')
            if 'joshi' in groups:
                archive = args.joshi_archive
                if archive is None:
                    archive = destination(args.root, 'data/raw/tsp-data.tar.gz')
                    report['records'].append(dict(group='joshi_download', **download(drive_endpoint('joshi'), archive, JOSHI_BYTES)))
                else:
                    report['records'].append(dict(group='joshi_archive_import', bytes=archive.stat().st_size,
                        sha256=digest(archive), origin='explicit_local_archive_not_fresh_official_download'))
                report['records'].append(dict(group='joshi_extract', **extract_joshi(archive, args.root, specs)))
            for spec in selected:
                if spec['group'] in {'invit', 'tsplib'}:
                    url = drive_endpoint('invit') if spec['group'] == 'invit' else spec['official_release_url']
                    report['records'].append(dict(group=spec['group'], **download(url,
                        destination(args.root, spec['target']), spec['bytes'], spec['sha256'])))
                elif spec['group'] == 'best':
                    page = small_best_page()
                    data = build_best(page, names)
                    require(len(data) == spec['bytes'] and hashlib.sha256(data).hexdigest() == spec['sha256'],
                            'Official reference-page derivation differs from original freeze')
                    target = destination(args.root, spec['target'])
                    if target.exists():
                        require(matches(target, spec), 'Existing reference file differs')
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open('xb') as stream:
                            stream.write(data)
                    report['records'].append(dict(group='best', derived_sha256=spec['sha256'],
                        official_page_sha256=hashlib.sha256(page).hexdigest(), official_page_bytes=len(page)))
            require(all(matches(destination(args.root, s['target']), s) for s in selected), 'Post-acquisition hash check failed')
            report['status'] = 'all_selected_frozen_inputs_verified'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if lock is not None:
            lock.close()
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'probe', 'fetch', 'verify', 'import-joshi'])
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--select', choices=['joshi', 'invit', 'tsplib', 'best'], action='append')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--joshi-archive', type=Path)
    parser.add_argument('--joshi-directory', type=Path)
    args = parser.parse_args()
    result = execute(args)
    print(json.dumps(dict(status=result['status'], receipt=str(args.output),
                          final_quality_read=False, geometry_parsed=False)))


if __name__ == '__main__':
    main()
