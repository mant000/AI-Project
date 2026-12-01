"""Synthetic archive/config contract tests; no network, compilation or final data."""
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest

import bootstrap_lkh as bootstrap


class ArchiveContracts(unittest.TestCase):
    def run_archive(self, members, expected, check=None, error=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'source.tar.gz'
            with tarfile.open(archive, 'w:gz') as bundle:
                for name, data, kind in members:
                    item = tarfile.TarInfo('LKH3-' + bootstrap.COMMIT + '/' + name)
                    if kind == 'link':
                        item.type = tarfile.SYMTYPE
                        item.linkname = '/etc/passwd'
                        bundle.addfile(item)
                    else:
                        item.size = len(data)
                        bundle.addfile(item, io.BytesIO(data))
            clone = root / 'source'
            clone.mkdir()
            if error:
                with self.assertRaisesRegex(RuntimeError, error):
                    bootstrap.unpack_pinned(archive, clone, expected)
            else:
                bootstrap.unpack_pinned(archive, clone, expected)
                check(clone)

    def test_only_allowlisted_source_is_written(self):
        data = b'pinned source'
        def check(clone):
            self.assertEqual([p.relative_to(clone).as_posix() for p in clone.rglob('*')], ['Makefile'])
            self.assertEqual((clone / 'Makefile').read_bytes(), data)
            self.assertFalse((clone.parent / 'escape').exists())
        self.run_archive([('Makefile', data, 'file'), ('examples/private.tsp', b'dataset', 'file'),
                          ('../escape', b'escape', 'file')],
                         {'Makefile': hashlib.sha256(data).hexdigest()}, check=check)

    def test_selected_symlink_is_rejected(self):
        self.run_archive([('Makefile', b'', 'link')], {'Makefile': 'unused'}, error='Unsafe')

    def test_duplicate_selected_file_is_rejected(self):
        data = b'pinned source'
        self.run_archive([('Makefile', data, 'file')] * 2,
                         {'Makefile': hashlib.sha256(data).hexdigest()}, error='duplicate')

    def test_missing_file_is_rejected(self):
        self.run_archive([], {'Makefile': 'unused'}, error='missing')

    def test_source_tampering_is_rejected(self):
        self.run_archive([('Makefile', b'tampered', 'file')], {'Makefile': '0' * 64}, error='SHA256 mismatch')

    def test_configuration_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp)
            (code / 'configs').mkdir()
            for name in bootstrap.CONFIG_SHA256:
                (code / 'configs' / name).write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'configuration differs'):
                bootstrap.load_manifest(code)


if __name__ == '__main__':
    unittest.main()
