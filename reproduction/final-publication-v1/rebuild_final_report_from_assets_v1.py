"""Actually rebuild a final report from the anonymous portable asset workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(c,m):
    if not c:raise ValueError(m)


def run(a):
    expected=read(a.expected/'format_verification.json')
    need(expected.get('scientific_evaluation_accepted') is True and
         expected['cpu_timing_and_full_supplement_acceptance_pending'] is False,'Final audited report required')
    need(expected['code_commit']==a.code_commit and expected['code_tag']==a.code_tag,'Code revision changed')
    manifest=read(a.workspace/'_bundle/manifest.json')
    for name,spec in manifest['files'].items():need(sha(a.workspace/name)==spec['sha256'],'Portable input changed: '+name)
    need(not a.output.exists(),'Use a new reconstruction directory')
    before=time.perf_counter();cpu=time.process_time()
    command=[sys.executable,'-B',str(a.workspace/'report_authoring/final/build_final_release_report.py'),
        '--values-directory',str(a.workspace/'report_authoring/final/inputs/full-supplements-v1'),
        '--code-commit',a.code_commit,'--code-tag',a.code_tag,'--font-directory',str(a.font_directory),'--output',str(a.output)]
    result=subprocess.run(command,cwd=a.workspace,capture_output=True,text=True)
    a.log.write_text(result.stdout+result.stderr,encoding='utf-8',newline='\n')
    need(result.returncode==0,'Fresh report render failed; retained log')
    need(read(a.output/'content_blocks.json')==read(a.expected/'content_blocks.json'),'Report content changed')
    import fitz
    with fitz.open(a.output/'GroupG042_Final.pdf') as new,fitz.open(a.expected/'GroupG042_Final.pdf') as old:
        need(len(new)==len(old)==5 and [p.get_text() for p in new]==[p.get_text() for p in old],'Fresh PDF page text changed')
    with zipfile.ZipFile(a.output/'final_report.docx') as new,zipfile.ZipFile(a.expected/'final_report.docx') as old:
        need(new.read('word/document.xml')==old.read('word/document.xml'),'Editable report body changed')
    for figure in (a.expected/'figures').glob('*.png'):
        need(sha(a.output/'figures'/figure.name)==sha(figure),'Fresh plot bytes changed')
    for name,spec in manifest['files'].items():need(sha(a.workspace/name)==spec['sha256'],'Source changed during rebuild')
    receipt=dict(status='passed_fresh_portable_final_report_render',code_commit=a.code_commit,code_tag=a.code_tag,
        body_pages=4,reference_pages=1,all_content_blocks_equal=True,all_five_PDF_page_texts_equal=True,
        DOCX_document_XML_equal=True,figure_PNG_bytes_equal=True,raw_fonts_distributed=False,
        shared_local_runtime_and_licensed_OS_fonts=True,new_environment_or_machine_claimed=False,
        source_input_manifest_sha256=sha(a.workspace/'_bundle/manifest.json'),
        original_report_PDF_sha256=sha(a.expected/'GroupG042_Final.pdf'),original_report_DOCX_sha256=sha(a.expected/'final_report.docx'),
        wall_seconds=time.perf_counter()-before,process_CPU_seconds=time.process_time()-cpu,
        no_solver_or_training_executed=True,final_delivery_complete=False)
    need(not a.receipt.exists(),'Preserve earlier receipts')
    a.receipt.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8',newline='\n');return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('workspace','expected','output','log','receipt'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--code-commit',required=True);p.add_argument('--code-tag',required=True)
    p.add_argument('--font-directory',type=Path,default=Path('C:/Windows/Fonts'));a=p.parse_args()
    for name in ('workspace','expected','output','log','receipt','font_directory'):setattr(a,name,getattr(a,name).resolve())
    print(json.dumps(run(a)))
