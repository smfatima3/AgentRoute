import hashlib,json,os,tarfile,time
from pathlib import Path
from quality_statistics import analyze
out=Path('/evidence');sources=Path('/sources');root=sources
def write(name,obj):
    dst=out/name;tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(dst);os.sync()
def main():
    last=0;seen=set()
    while True:
        now=time.time()
        shards=[sources/'shard0',sources/'shard1']
        n=sum(len(list(s.glob('[0-9]*.json'))) for s in shards)
        ready=all((s/'complete.json').exists() for s in shards)
        if now-last>=1200 or ready and not (out/'quality-summary.json').exists():
            paths=[p for p in sources.glob('*/*.json') if p.name not in ('progress.json','resources.json') and str(p) not in seen]
            name=f'checkpoint-{int(now)}.tar.gz'
            with tarfile.open(out/(name+'.partial'),'w:gz') as arc:
                for p in paths:arc.add(p,arcname=str(p.relative_to(sources)),recursive=False)
            archive=out/name;(out/(name+'.partial')).replace(archive)
            with tarfile.open(archive) as arc:assert len(arc.getmembers())==len(paths)
            seen.update(map(str,paths));write('latest.json',{'archive':name,'new_files':len(paths),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'quality_count':n,'timestamp':now});last=now
        if ready and not (out/'quality-summary.json').exists():write('quality-summary.json',analyze(root))
        if ready and all((s/'shutdown.json').exists() for s in sources.glob('live*')) and all((s/'shutdown.json').exists() for s in sources.glob('net*')):break
        time.sleep(45)
if __name__=='__main__':main()
