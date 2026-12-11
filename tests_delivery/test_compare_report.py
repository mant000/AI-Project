"""Report integrity gates without installing or running a PDF/Word renderer."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile


class TextOnlyPDF:
    """Five fixed text pages; image and rendering claims are deliberately absent."""
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __len__(self):
        return 5

    def __iter__(self):
        return iter([SimpleNamespace(get_text=lambda: 'unchanged page text')] * 5)


spec = importlib.util.spec_from_file_location(
    'compare_report_v2', Path(__file__).resolve().parents[1] / 'reproduction/report-v2/compare_report.py')
module = importlib.util.module_from_spec(spec)
# The delivery test suite requires only the CPU environment, not report packages.
with patch.dict(sys.modules, {'fitz': SimpleNamespace(open=lambda path: TextOnlyPDF())}):
    spec.loader.exec_module(module)


class ReportIntegrityContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.rebuilt = Path(self.temporary.name) / 'rebuilt'
        self.published = Path(self.temporary.name) / 'published'
        for root in (self.rebuilt, self.published):
            (root / 'figures').mkdir(parents=True)
            (root / 'GroupG042_Final.pdf').write_bytes(b'unchanged PDF bytes')
            with zipfile.ZipFile(root / 'final_report.docx', 'w') as archive:
                archive.writestr('word/document.xml', '<document>unchanged body</document>')
                archive.writestr('word/media/image1.png', b'unchanged embedded figure')
            (root / 'figures/mechanism.png').write_bytes(b'unchanged figure')
            (root / 'content_blocks.json').write_text('[{"kind": "p", "text": "unchanged"}]', encoding='utf-8')
            proof = {'code_commit': 'a' * 40, 'code_tag': 'cs5491-final-v2'}
            for filename, key in [('GroupG042_Final.pdf', 'pdf_sha256'), ('final_report.docx', 'docx_sha256')]:
                proof[key] = hashlib.sha256((root / filename).read_bytes()).hexdigest()
            (root / 'format_verification.json').write_text(json.dumps(proof), encoding='utf-8')

    def test_rebuilt_pdf_and_docx_edits_are_rejected_before_content_comparison(self):
        for filename, expected in [('GroupG042_Final.pdf', 'Rebuilt PDF'), ('final_report.docx', 'Rebuilt DOCX')]:
            with self.subTest(filename=filename):
                path = self.rebuilt / filename
                original = path.read_bytes()
                path.write_bytes(original + b'changed after renderer receipt')
                try:
                    with self.assertRaisesRegex(ValueError, expected):
                        module.compare(self.rebuilt, self.published)
                finally:
                    path.write_bytes(original)

    def test_missing_or_extra_figure_inventory_is_rejected(self):
        figure = self.rebuilt / 'figures/mechanism.png'
        figure.rename(figure.with_name('unexpected.png'))
        with self.assertRaisesRegex(ValueError, 'inventory differs'):
            module.compare(self.rebuilt, self.published)
        figure.with_name('unexpected.png').unlink()
        (self.published / 'figures/mechanism.png').unlink()
        with self.assertRaisesRegex(ValueError, 'figures are missing'):
            module.compare(self.rebuilt, self.published)

    def test_font_dependent_png_difference_requires_visual_review(self):
        same = module.compare(self.rebuilt, self.published)
        self.assertEqual(same['status'], 'passed_report_content_comparison')
        self.assertFalse(same['requires_figure_visual_review'])
        (self.rebuilt / 'figures/mechanism.png').write_bytes(b'different platform rendering')
        different = module.compare(self.rebuilt, self.published)
        self.assertEqual(different['status'], 'passed_report_content_comparison')
        self.assertTrue(different['requires_figure_visual_review'])
        self.assertFalse(different['figure_png_bytes_equal'])
        self.assertFalse(different['visual_equivalence_verified'])
        self.assertTrue(different['rebuilt_artifacts_match_render_receipt'])


if __name__ == '__main__':
    unittest.main()
