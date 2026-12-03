"""Verify and assemble result archives from a separately pinned asset checkout."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,tarfile

def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):value.update(chunk)
    return value.hexdigest()

def inside(root,name):
    name=PurePosixPath(name)
    if name.is_absolute() or '..' in name.parts or '\\' in str(name):raise ValueError('Unsafe archive path')
    target=(Path(root)/Path(*name.parts)).resolve()
    if not target.is_relative_to(Path(root).resolve()):raise ValueError('Path escapes target')
    return target

def verify(path,spec):
    if Path(path).stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:raise ValueError('Checksum mismatch: '+str(path))

def assemble(checkout,output):
    checkout,output=Path(checkout),Path(output)
    manifest=json.loads((checkout/'final_outputs_manifest.json').read_text('utf-8'))
    archives=manifest['archives']
    # Verify the entire checkout before writing any assembled archive.
    for spec in archives.values():
        for part in spec['parts']:verify(inside(checkout,part['path']),part)
    output.mkdir(parents=True,exist_ok=True);result={}
    for name,spec in archives.items():
        target=inside(output,name+'.tar.gz')
        if target.exists():verify(target,spec)
        else:
            temporary=target.with_name(target.name+'.partial')
            with temporary.open('xb') as stream:
                for part in spec['parts']:
                    with inside(checkout,part['path']).open('rb') as source:
                        for chunk in iter(lambda:source.read(8*1024**2),b''):stream.write(chunk)
            verify(temporary,spec);temporary.replace(target)
        result[name]=target
    return manifest,result

def extract_archive(archive,output):
    output=Path(output);seen=set();files=0
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            if member.name in seen:raise ValueError('Duplicate archive member')
            seen.add(member.name);target=inside(output,member.name)
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            if not member.isfile():raise ValueError('Nonregular archive member')
            payload=tar.extractfile(member);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                value=hashlib.sha256()
                for chunk in iter(lambda:payload.read(8*1024**2),b''):value.update(chunk)
                if target.stat().st_size!=member.size or digest(target)!=value.hexdigest():raise ValueError('Existing result differs: '+str(target))
            else:
                temporary=target.with_name(target.name+'.partial')
                with temporary.open('xb') as stream:
                    for chunk in iter(lambda:payload.read(8*1024**2),b''):stream.write(chunk)
                if temporary.stat().st_size!=member.size:raise ValueError('Truncated archive member')
                temporary.replace(target)
            files+=1
    return files

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--extract-to',type=Path)
    args=parser.parse_args();manifest,archives=assemble(args.checkout,args.output)
    counts={}
    if args.extract_to:
        for name,path in archives.items():counts[name]=extract_archive(path,inside(args.extract_to,name))
    print(json.dumps(dict(status='passed_archive_bytes_and_optional_extraction',
        catalog_status=manifest['status'],full_final_acceptance=manifest.get('full_final_acceptance',False),
        archives={n:dict(path=str(p.resolve()),sha256=digest(p)) for n,p in archives.items()},
        extracted_files=counts,no_evaluation_or_training_launched=True)))

if __name__=='__main__':main()
