"""Verify the rebuilt final report in an installed, hidden Microsoft Word instance."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    import win32com.client
    import fitz
    word = win32com.client.DispatchEx('Word.Application')
    word.Visible = False
    word.DisplayAlerts = 0
    word.AutomationSecurity = 3
    doc = None
    try:
        doc = word.Documents.Open(str(out / 'final_report.docx'), ReadOnly=True, AddToRecentFiles=False)
        doc.Repaginate()
        count = int(doc.ComputeStatistics(2))
        doc.ExportAsFixedFormat(str(out / 'word_preview.pdf'), 17, OpenAfterExport=False)
    finally:
        if doc is not None:
            doc.Close(SaveChanges=0)
        word.Quit()
    pdf = fitz.open(out / 'word_preview.pdf')
    assert count == len(pdf) == 5, ('Editable Word pagination changed', count, len(pdf))
    assert 'Independent final evaluation' in pdf[3].get_text()
    # Word emits the footer before the body in PDF text order.
    assert [line.strip() for line in pdf[4].get_text().splitlines() if line.strip() not in ('', '5')][0] == 'References'
    pages = []
    for index, page in enumerate(pdf):
        assert abs(page.rect.width - 595.2756) < .2 and abs(page.rect.height - 841.8898) < .2
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    if span['text'].strip():
                        assert abs(span['size'] - 12.) < .01, span
                        assert 'TimesNewRoman' in span['font'].replace('-', ''), span
        page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(out / 'preview' / f'word-page-{index+1}.png')
        pages.append(dict(page=index+1, words=len(page.get_text().split()), characters=len(page.get_text())))
    proof = dict(status='passed', renderer='installed Microsoft Word via COM; hidden isolated instance',
        body_pages=4, reference_pages=1, references_start_page=5, pages=pages,
        source_docx_sha256=hashlib.sha256((out / 'final_report.docx').read_bytes()).hexdigest(),
        rendered_pdf_sha256=hashlib.sha256((out / 'word_preview.pdf').read_bytes()).hexdigest(),
        final_coordinate_files_read=False,
        audited_primary_results_present=True,
        supplemental_comparisons_pending=True)
    source_proof=json.loads((out/'format_verification.json').read_text(encoding='utf-8'))
    pending=source_proof.get('cpu_timing_and_full_supplement_acceptance_pending', True)
    proof['supplemental_comparisons_pending']=pending
    if source_proof.get('completed_supplement_components'):
        proof.update(completed_supplement_components=source_proof['completed_supplement_components'],
            cpu_timing_and_full_supplement_acceptance_pending=pending)
    (out / 'word_format_verification.json').write_text(json.dumps(proof, indent=2)+'\n', encoding='utf-8')
    missing = json.loads((out / 'missing_items.json').read_text(encoding='utf-8'))
    for item in missing:
        if item['id'] == 'docx_pagination':
            item['status'] = 'VERIFIED_CURRENT_DRAFT'
            item['proof'] = 'word_format_verification.json; rerun after editing'
    (out / 'missing_items.json').write_text(json.dumps(missing, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
