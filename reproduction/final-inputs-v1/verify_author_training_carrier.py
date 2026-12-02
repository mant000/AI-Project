#!/usr/bin/env python3
"""Verify two complete author-train files in the freshly obtained official tar.

No network, coordinate parser, evaluator, training, or production-runtime write.
Each execution uses a new evidence directory. Extraction is optional and only
publishes the two fixed train members after both hashes and full gzip CRC pass.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time

METADATA_SHA256 = 'e5f70f84f68cd24adb1ec32e2cf15a8b52a12e5938803ab0fb286c3ff585b26d'
CARRIER_SHA256 = 'e3dce1f26af3e846f06c80dd0c1015a6cc20e39ceec7f63042f3bf0c3cf8347c'
CARRIER_BYTES = 5842160744
DOWNLOAD_RECEIPT_SHA256 = '10c6bdf3b969bf714c825c3c2c0612d31daf677270cd0342ad31c35daada54ae'
MEMBERS = ('data/tsp/tsp50_train_concorde.txt', 'data/tsp/tsp100_train_concorde.txt')
BLOCK = 8 * 1024 ** 2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def expectations(metadata):
    if digest(metadata) != METADATA_SHA256:
        raise ValueError('Historical joshi_received_files metadata hash mismatch')
    data = json.loads(metadata.read_text(encoding='utf-8'))
    return {name: {key: data['files'][name][key] for key in ('bytes', 'sha256')}
            for name in MEMBERS}


def scan(carrier, expected, staging=None, progress=None):
    """Opaque streaming only. Never extract unselected paths, links or devices."""
    seen, results = set(), []
    with gzip.open(carrier, 'rb') as gz:
        with tarfile.open(fileobj=gz, mode='r|') as archive:
            for member in archive:
                name = member.name.removeprefix('./')
                if name not in expected:
                    continue
                spec = expected[name]
                if name in seen or not member.isfile() or member.size != spec['bytes']:
                    raise ValueError('Duplicate, non-regular or wrong-size selected train member: ' + name)
                seen.add(name)
                dst = None
                if staging is not None:
                    staging.mkdir(parents=True, exist_ok=True)
                    dst = (staging / Path(name).name).open('xb')
                h, count, last = hashlib.sha256(), 0, 0
                try:
                    with archive.extractfile(member) as source:
                        for block in iter(lambda: source.read(BLOCK), b''):
                            count += len(block)
                            h.update(block)
                            if dst is not None:
                                dst.write(block)
                            if progress and count - last >= 64 * 1024 ** 2:
                                progress({'member': name, 'member_bytes': count, 'expected_bytes': spec['bytes']})
                                last = count
                finally:
                    if dst is not None:
                        dst.close()
                if count != spec['bytes'] or h.hexdigest() != spec['sha256']:
                    raise ValueError('Whole author-train member differs from historical hash: ' + name)
                results.append({'member': name, 'bytes': count, 'sha256': h.hexdigest()})
        # Tar EOF is not enough: consume the rest of gzip to validate its CRC.
        while gz.read(BLOCK):
            pass
    if seen != set(expected):
        raise ValueError('A required complete author-train member is absent')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'verify', 'extract'])
    parser.add_argument('--carrier', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New evidence/training-only directory')
    parser.add_argument('--six-source-receipt', type=Path,
                        help='Successful original helper verify receipt for all six fresh final sources')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--cpu', type=int, default=111)
    args = parser.parse_args()
    expected = expectations(args.metadata)
    report = {'status': 'planned', 'action': args.action, 'members': expected,
              'carrier_path': str(args.carrier.resolve()), 'carrier_bytes': CARRIER_BYTES,
              'carrier_sha256': CARRIER_SHA256, 'carrier_sha_is_new_receipt_not_historical_freeze': True,
              'official_download_receipt_sha256': DOWNLOAD_RECEIPT_SHA256,
              'metadata_sha256': METADATA_SHA256, 'script_sha256': digest(__file__),
              'output': str(args.output.resolve()), 'additional_extracted_bytes':
              sum(row['bytes'] for row in expected.values()) if args.action == 'extract' else 0,
              'carrier_retained': True, 'coordinates_parsed': False, 'training_executed': False,
              'final_quality_read': False, 'production_legacy_modified': False}
    if args.action == 'plan':
        print(json.dumps(report, indent=2))
        return
    if not args.execute:
        raise ValueError('Verification/extraction requires --execute; plan performs no payload read')
    if args.six_source_receipt is None:
        raise ValueError('Complete six-source verification is required before carrier reuse')
    six = json.loads(args.six_source_receipt.read_text(encoding='utf-8'))
    if (six.get('status') != 'all_selected_frozen_inputs_verified' or six.get('action') != 'verify'
        or six.get('freeze_sha256') != 'f8632ebd68ce0d2c0196cf8fead17fdc16af224276486a318827d3982665f6ad'
        or len(six.get('selected_inputs', [])) != 6 or len(six.get('records', [])) != 6
        or any(row.get('verified') is not True for row in six['records'])
        or {row['target'] for row in six['records']} != {row['target'] for row in six['full_inventory']}):
        raise ValueError('Not a complete successful six-source verification receipt')
    report['six_source_receipt_sha256'] = digest(args.six_source_receipt)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError('Require a new output directory under an existing parent')
    if args.carrier.resolve().is_relative_to(args.output.resolve()):
        raise ValueError('Carrier must remain outside the new output')
    free = shutil.disk_usage(args.output.parent).free
    if free < report['additional_extracted_bytes'] + 20 * 1024 ** 3:
        raise ValueError('Insufficient 20 GiB storage reserve plus selected extraction size')
    if hasattr(os, 'statvfs') and os.statvfs(args.output.parent).f_favail < 50000:
        raise ValueError('Insufficient 50,000 free inode reserve')
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {args.cpu})
        os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
    args.output.mkdir()
    report.update(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  status='running', free_bytes_at_start=free)
    save(args.output / 'started.json', report)
    started_wall, started_cpu = time.monotonic(), time.process_time()
    try:
        save(args.output / 'progress.json', {'phase': 'whole_carrier_sha256'})
        if args.carrier.stat().st_size != CARRIER_BYTES or digest(args.carrier) != CARRIER_SHA256:
            raise ValueError('Fresh carrier no longer matches its new official-download receipt')
        staging = args.output / '.staging' if args.action == 'extract' else None
        report['verified_members'] = scan(args.carrier, expected, staging,
            lambda value: save(args.output / 'progress.json', {'phase': 'train_member_scan', **value}))
        report['gzip_crc_verified'] = True
        if staging is not None:
            destination = args.output / 'data/tsp'
            destination.parent.mkdir()
            staging.replace(destination)
        report['status'] = 'all_two_complete_train_members_verified'
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                      host_wall_seconds=time.monotonic() - started_wall,
                      host_process_cpu_seconds=time.process_time() - started_cpu)
        save(args.output / 'result.json', report)
        save(args.output / 'progress.json', {'phase': 'finished', 'status': report['status']})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
