"""Recover immutable provider files, including partial attempts, for the AWS transfer."""
import concurrent.futures, hashlib, json, os, time
from pathlib import Path, PurePosixPath
import modal
root=Path(__file__).resolve().parents[2]
out=root/'outputs/agentroute_five_experiments'
dest=root/'outputs/sagemaker_test1/modal_evidence'
def transfer(item):
    vol,path,size=item
    rel=PurePosixPath(path)
    if rel.is_absolute() or '..' in rel.parts:raise ValueError(path)
    target=dest/vol/path
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.is_file():
        for attempt in range(3):
            try:
                tmp=target.with_suffix(target.suffix+'.partial')
                with tmp.open('wb') as f:
                    for chunk in modal.Volume.from_name(vol).read_file(path):f.write(chunk)
                assert tmp.stat().st_size==size
                tmp.replace(target)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
    assert target.stat().st_size==size
    with target.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(volume=vol,path=path,size=size,sha256=sha)
def main():
    volumes=set()
    for pattern in ['transport_?.json','transport_?_retry.json','live_*.json','e4_ordinary.json','e4_constrained.json','e5-*.json']:
        for p in out.glob(pattern):
            reg=json.loads(p.read_text());volumes.add(reg['volume']);v=modal.Volume.from_name(reg['volume'])
            listed={e.path for e in v.iterdir('/')}
            for name in ['hosts.json','resources.json']:
                if name in listed:
                    for r in json.loads(b''.join(v.read_file(name))):
                        if r.get('volume'):volumes.add(r['volume'])
    items=[]
    for name in sorted(volumes):
        for e in modal.Volume.from_name(name).iterdir('/',recursive=True):
            if e.type.name!='FILE':continue
            if name.startswith('agentroute-live-') and e.path.startswith('cell-'):continue # local verified live-results export
            items.append((name,e.path,e.size))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:records=list(pool.map(transfer, sorted(items,key=lambda x:-x[2])))
    (dest/'manifest.json').write_text(json.dumps(records,indent=2));print(len(records),sum(r['size'] for r in records))
if __name__=='__main__':main()

