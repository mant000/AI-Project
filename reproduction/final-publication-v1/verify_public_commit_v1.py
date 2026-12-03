"""Verify anonymous codeload bytes against raw committed blobs; optionally restore."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import subprocess
import tarfile
import time
import urllib.request


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def verify(repo,commit,archive,output,extract):
    start=time.perf_counter();cpu=time.process_time()
    if not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('Require a fixed40-character commit')
    if output.exists():raise ValueError('Preserve previous verification receipts')
    rows=[]
    tree=subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','-z',commit])
    for row in tree.split(b'\0'):
        if not row:continue
        metadata,name=row.split(b'\t',1);mode,kind,oid=metadata.split()
        if kind!=b'blob' or mode not in (b'100644',b'100755'):raise ValueError('Unsupported Git entry')
        rows.append((name.decode('utf-8'),oid))
    batch=subprocess.run(['git','-C',str(repo),'cat-file','--batch'],input=b'\n'.join(oid for _,oid in rows)+b'\n',
                         capture_output=True,check=True).stdout
    expected={};offset=0
    for name,oid in rows:
        end=batch.index(b'\n',offset);actual,kind,size=batch[offset:end].split();size=int(size)
        content=batch[end+1:end+1+size]
        if actual!=oid or kind!=b'blob' or hashlib.sha1(b'blob '+str(size).encode()+b'\0'+content).hexdigest().encode()!=oid:
            raise ValueError('Git raw blob mismatch')
        expected[name]=hashlib.sha256(content).hexdigest();offset=end+size+2
    if offset!=len(batch):raise ValueError('Extra cat-file payload')
    del batch
    url='https://codeload.github.com/mant000/AI-Project/tar.gz/'+commit
    downloaded=False;download_wall=None
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True);temporary=archive.with_name(archive.name+'.partial')
        before=time.perf_counter();opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url,timeout=90) as response,temporary.open('xb') as f:
            for chunk in iter(lambda:response.read(8*1024**2),b''):f.write(chunk)
        temporary.replace(archive);download_wall=time.perf_counter()-before;downloaded=True
    actual={}
    with tarfile.open(archive,'r|gz') as tar:
        for item in tar:
            if item.isdir():continue
            name='/'.join(item.name.split('/')[1:]);path=PurePosixPath(name)
            if not item.isfile() or name in actual or path.is_absolute() or '..' in path.parts or '\\' in name:
                raise ValueError('Unsafe/duplicate archive member')
            h=hashlib.sha256()
            with tar.extractfile(item) as f:
                for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
            actual[name]=h.hexdigest()
    if actual!=expected:raise ValueError('Anonymous archive differs from raw committed Git blobs')
    if extract:
        if extract.exists():raise ValueError('Use a new anonymous source directory')
        extract.mkdir(parents=True)
        with tarfile.open(archive) as tar:
            for item in tar:
                if item.isdir():continue
                name=PurePosixPath('/'.join(item.name.split('/')[1:]));target=extract/Path(*name.parts)
                target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(item) as f,target.open('xb') as out:
                    for chunk in iter(lambda:f.read(8*1024**2),b''):out.write(chunk)
                target.chmod(item.mode & 0o777)
                if sha(target)!=expected[name.as_posix()]:raise ValueError('Restored Git bytes differ')
    receipt=dict(status='passed_anonymous_archive_matches_all_raw_git_blobs',at_utc=datetime.now(timezone.utc).isoformat(),
        url=url,commit=commit,archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,files=len(actual),
        all_committed_file_bytes_match=True,anonymous_HTTP_download_performed_this_run=downloaded,
        existing_archive_reused=not downloaded,download_wall_seconds=download_wall,
        wall_seconds=time.perf_counter()-start,process_CPU_seconds=time.process_time()-cpu,
        extracted_to=str(extract.resolve()) if extract else None,solver_or_training_executed=False,
        final_delivery_complete=False,helper_sha256=sha(__file__))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8',newline='\n');return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--commit',required=True)
    for name in ('archive','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--extract-to',type=Path)
    a=p.parse_args();print(json.dumps(verify(a.repo,a.commit,a.archive,a.output,a.extract_to)))
