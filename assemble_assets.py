"""Verify this asset checkout, assemble owned exports, and optionally restore raw models."""
import argparse,hashlib,json,tarfile
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def inside(root,name):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError('Asset path escapes root')
    return p

def verify(path,spec):
    if path.stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:
        raise ValueError('Asset checksum mismatch: '+str(path))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('assembled'))
    ap.add_argument('--legacy-root',type=Path,help='Restore only the three frozen raw checkpoints here')
    a=ap.parse_args();root=Path(__file__).resolve().parent
    manifest=json.loads((root/'asset_manifest.json').read_text(encoding='utf-8'))
    for name,spec in manifest['reproduction_files'].items():verify(inside(root,name),spec)
    owned=manifest['owned_model_archive'];raw=manifest['raw_neural_archive']
    for spec in owned['parts']:verify(inside(root,spec['path']),spec)
    verify(inside(root,raw['path']),raw)
    a.output.mkdir(parents=True,exist_ok=True)
    final=inside(a.output,owned['filename'])
    if final.exists():verify(final,owned)
    else:
        temporary=final.with_suffix(final.suffix+'.tmp')
        with temporary.open('xb') as out:
            for spec in owned['parts']:
                with inside(root,spec['path']).open('rb') as stream:
                    for block in iter(lambda:stream.read(8*1024**2),b''):out.write(block)
        verify(temporary,owned);temporary.replace(final)
    restored=0
    if a.legacy_root:
        with tarfile.open(inside(root,raw['path']),'r:gz') as archive:
            seen=set()
            for member in archive:
                if not member.isfile() or member.name not in raw['files'] or member.name in seen:
                    raise ValueError('Unexpected raw checkpoint member')
                data=archive.extractfile(member).read();spec=raw['files'][member.name]
                if len(data)!=spec['bytes'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:
                    raise ValueError('Raw checkpoint mismatch')
                target=inside(a.legacy_root,member.name)
                if target.exists():verify(target,spec)
                else:target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
                seen.add(member.name);restored+=1
            if seen!=set(raw['files']):raise ValueError('Missing raw checkpoint')
    print(json.dumps(dict(status='passed',owned_archive=str(final.resolve()),owned_archive_sha256=digest(final),raw_models_restored=restored,training_executed=False)))

if __name__=='__main__':main()
