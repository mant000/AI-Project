"""Compare rebuilt report content with the separately published report release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import fitz


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(rebuilt, published):
    """Compare semantic content and editable body; report font-dependent bytes."""
    proof = read(published / 'format_verification.json')
    current = read(rebuilt / 'format_verification.json')
    if (proof['code_commit'], proof['code_tag']) != (current['code_commit'], current['code_tag']):
        raise ValueError('Report code revision differs')
    if sha(published / 'GroupG042_Final.pdf') != proof['pdf_sha256']:
        raise ValueError('Published PDF changed')
    if sha(published / 'final_report.docx') != proof['docx_sha256']:
        raise ValueError('Published DOCX changed')
    if sha(rebuilt / 'GroupG042_Final.pdf') != current['pdf_sha256']:
        raise ValueError('Rebuilt PDF changed after rendering')
    if sha(rebuilt / 'final_report.docx') != current['docx_sha256']:
        raise ValueError('Rebuilt DOCX changed after rendering')
    blocks_equal = read(rebuilt / 'content_blocks.json') == read(published / 'content_blocks.json')
    with fitz.open(rebuilt / 'GroupG042_Final.pdf') as a, fitz.open(published / 'GroupG042_Final.pdf') as b:
        norm = lambda text: re.sub(r'\s+', '', text)
        page_text_equal = len(a) == len(b) == 5 and [norm(p.get_text()) for p in a] == [norm(p.get_text()) for p in b]
    with zipfile.ZipFile(rebuilt / 'final_report.docx') as a, zipfile.ZipFile(published / 'final_report.docx') as b:
        xml_equal = a.read('word/document.xml') == b.read('word/document.xml')
    published_figures = sorted((published / 'figures').glob('*.png'))
    rebuilt_figures = sorted((rebuilt / 'figures').glob('*.png'))
    if not published_figures or [p.name for p in published_figures] != [p.name for p in rebuilt_figures]:
        raise ValueError('Report figures are missing or their inventory differs')
    figure_bytes_equal = all(sha(rebuilt / 'figures' / p.name) == sha(p) for p in published_figures)
    return {'status': 'passed_report_content_comparison' if blocks_equal and page_text_equal and xml_equal else 'failed_report_content_comparison',
            'code_commit': proof['code_commit'], 'code_tag': proof['code_tag'],
            'content_blocks_equal': blocks_equal, 'five_pdf_page_texts_equal_ignoring_whitespace': page_text_equal,
            'docx_document_xml_equal': xml_equal, 'figure_png_bytes_equal': figure_bytes_equal,
            'rebuilt_artifacts_match_render_receipt': True,
            'requires_figure_visual_review': not figure_bytes_equal,
            'comparison_scope': 'Exact content blocks and DOCX body XML; five PDF page texts ignoring whitespace; nonempty matching PNG inventory',
            'visual_equivalence_verified': False,
            'visual_scope': 'This comparison does not inspect page layout or figure meaning; differing PNG bytes require visual review even when text comparison passes',
            'font_or_platform_byte_identity_required': False,
            'rebuilt_pdf_sha256': sha(rebuilt / 'GroupG042_Final.pdf'),
            'published_pdf_sha256': sha(published / 'GroupG042_Final.pdf'),
            'rebuilt_docx_sha256': sha(rebuilt / 'final_report.docx'),
            'published_docx_sha256': sha(published / 'final_report.docx'),
            'new_solver_or_training_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuilt', type=Path, required=True)
    parser.add_argument('--published', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new comparison receipt')
    result = compare(args.rebuilt.resolve(), args.published.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))
    if result['status'] != 'passed_report_content_comparison':
        raise SystemExit(1)
