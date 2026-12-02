import hashlib
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from verify_author_training_carrier import scan


class TrainingCarrierContract(unittest.TestCase):
    def archive(self, path, members):
        with tarfile.open(path, 'w:gz') as archive:
            for name, payload, kind in members:
                item = tarfile.TarInfo(name)
                item.type = kind
                item.size = len(payload) if kind == tarfile.REGTYPE else 0
                item.linkname = '/unselected/path'
                archive.addfile(item, io.BytesIO(payload) if kind == tarfile.REGTYPE else None)

    def test_selected_whole_hash_only_and_unsafe_unselected_path_never_extracted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); carrier = root / 'fixture.gz'; stage = root / 'stage'
            data = b'training fixture\n'; name = 'data/tsp/train.txt'
            self.archive(carrier, [('../../escape', b'unselected', tarfile.REGTYPE),
                                   (name, data, tarfile.REGTYPE)])
            expected = {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}}
            self.assertEqual(scan(carrier, expected, stage)[0]['bytes'], len(data))
            self.assertEqual(list(stage.iterdir()), [stage / 'train.txt'])
            self.assertEqual((stage / 'train.txt').read_bytes(), data)

    def test_duplicates_links_wrong_hash_missing_and_crc_failure_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); carrier = root / 'fixture.gz'; name = 'data/tsp/train.txt'; data = b'x'
            expected = {name: {'bytes': 1, 'sha256': hashlib.sha256(data).hexdigest()}}
            for members in [[(name, data, tarfile.REGTYPE)] * 2,
                            [(name, data, tarfile.SYMTYPE)], [],
                            [(name, b'y', tarfile.REGTYPE)]]:
                self.archive(carrier, members)
                with self.assertRaises(ValueError):
                    scan(carrier, expected)
            self.archive(carrier, [(name, data, tarfile.REGTYPE)])
            contents = bytearray(carrier.read_bytes()); contents[-8] ^= 1; carrier.write_bytes(contents)
            with self.assertRaises((OSError, EOFError, tarfile.ReadError)):
                scan(carrier, expected)


if __name__ == '__main__':
    unittest.main()
