"""Synthetic contracts only: no network, real coordinates, GPU, or evaluator."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import fetch_final_sources as f


def spec(name, data):
    return dict(group='joshi', target='data/author_received/' + name,
                archive_member=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers


class FinalSourceContracts(unittest.TestCase):
    def test_install_never_publishes_wrong_or_overwrites_conflicting_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, target = root / 'source', root / 'target'
            wanted = spec('data/tsp/test.txt', b'correct')
            source.write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                f.verified_install(source, target, wanted)
            self.assertFalse(target.exists())
            source.write_bytes(b'correct')
            target.write_bytes(b'preexisting')
            with self.assertRaises(ValueError):
                f.verified_install(source, target, wanted)
            self.assertEqual(target.read_bytes(), b'preexisting')

    def test_resume_validates_identity_prefix_and_discards_only_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            part, side = root / 'sample.part', root / 'sample.part.json'
            identity = {'bytes': 8, 'url': 'fixed', 'sha256': 'fixed'}
            part.write_bytes(b'goodTAIL')
            f.atomic_json(side, dict(identity=identity, committed_bytes=4,
                                    prefix_sha256=hashlib.sha256(b'good').hexdigest()))
            with self.assertRaises(ValueError):
                f.restore_partial(part, side, dict(identity, url='different'))
            self.assertEqual(part.read_bytes(), b'goodTAIL')
            self.assertEqual(f.restore_partial(part, side, identity), 4)
            self.assertEqual(part.read_bytes(), b'good')
            part.write_bytes(b'evil')
            with self.assertRaises(ValueError):
                f.restore_partial(part, side, identity)

    def test_range_mismatch_does_not_append_and_exact_resume_verifies_whole_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'archive'
            part, side = Path(str(target) + '.part'), Path(str(target) + '.part.json')
            url = 'https://comopt.ifi.uni-heidelberg.de/source'
            body = b'complete'
            sha = hashlib.sha256(body).hexdigest()
            identity = dict(url=url, bytes=len(body), sha256=sha, freeze_sha256=f.FREEZE_SHA256)
            part.write_bytes(body[:3])
            f.atomic_json(side, dict(identity=identity, committed_bytes=3,
                                    prefix_sha256=hashlib.sha256(body[:3]).hexdigest()))
            with patch.object(f, 'request', return_value=Response(body, 200, {})):
                with self.assertRaises(ValueError):
                    f.download(url, target, len(body), sha)
            self.assertEqual(part.read_bytes(), body[:3])
            self.assertFalse(target.exists())
            with patch.object(f, 'request', return_value=Response(body[3:], 206,
                    {'Content-Range': 'bytes 3-7/8', 'Content-Type': 'application/octet-stream'})) as call:
                result = f.download(url, target, len(body), sha)
            self.assertEqual(call.call_args.args[1], {'Range': 'bytes=3-7'})
            self.assertEqual(target.read_bytes(), body)
            self.assertEqual(result['sha256'], sha)

    def test_whole_hash_failure_keeps_bytes_unpublished(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'archive'
            with patch.object(f, 'request', return_value=Response(b'bad', 206,
                    {'Content-Range': 'bytes 0-2/3'})):
                with self.assertRaises(ValueError):
                    f.download('https://comopt.ifi.uni-heidelberg.de/source', target, 3,
                               hashlib.sha256(b'yes').hexdigest())
            self.assertFalse(target.exists())
            self.assertEqual(Path(str(target) + '.part').read_bytes(), b'bad')

    def test_joshi_exact_members_ignore_unselected_paths_and_reject_duplicates_crc(self):
        members = [('data/tsp/test1.txt', b'fixture1'), ('data/tsp/test2.txt', b'fixture2'),
                   ('data/tsp/test3.txt', b'fixture3')]
        specs = [spec(name, data) for name, data in members]
        for bad in [None, 'duplicate', 'crc']:
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                raw = io.BytesIO()
                with tarfile.open(fileobj=raw, mode='w') as archive:
                    for name, data in members + [('../../escape.txt', b'ignored')] + (members[:1] if bad == 'duplicate' else []):
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                compressed = bytearray(gzip.compress(raw.getvalue(), mtime=0))
                if bad == 'crc':
                    compressed[-8] ^= 1
                source = root / 'source.gz'
                source.write_bytes(compressed)
                if bad:
                    with self.assertRaises((ValueError, OSError, tarfile.ReadError)):
                        f.extract_joshi(source, root / 'runtime', specs)
                    self.assertFalse((root / 'runtime/data/author_received').exists())
                else:
                    f.extract_joshi(source, root / 'runtime', specs)
                    for s in specs:
                        self.assertTrue(f.matches(root / 'runtime' / s['target'], s))
                self.assertFalse((root / 'escape.txt').exists())

    def test_reference_serialization_and_missing_or_ambiguous_values(self):
        data = f.build_best(b'<li>b2 : 42</li><li>a1 : 12</li>', ['a1', 'b2'])
        self.assertEqual(data, b'{\r\n  "a1": 12,\r\n  "b2": 42\r\n}')
        for page in [b'<li>a1 : 12</li>', b'<li>a1 : 12</li><li>a1 : 13</li><li>b2 : 42</li>']:
            with self.assertRaises(ValueError):
                f.build_best(page, ['a1', 'b2'])

    def test_paths_redirects_and_single_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                f.destination(folder, '../escape')
            lock = f.acquire_lock(folder)
            try:
                with self.assertRaises(OSError):
                    f.acquire_lock(folder)
            finally:
                lock.close()
            f.acquire_lock(folder).close()
        for url in ['http://drive.google.com/file', 'https://example.org/file',
                    'https://secret@drive.google.com/file', 'https://drive.google.com.evil.org/file']:
            with self.assertRaises(ValueError):
                f.official_url(url)


if __name__ == '__main__':
    unittest.main()
