"""Checkpoint committed provider files using fresh Volume listings."""
import hashlib,io,json,os,tarfile,time
from pathlib import Path
import modal
out=Path('/evidence')
registry=json.loads(Path('/opt/registry.json').read_text())
seen=set()
for manifest in out.glob('remote-index-*.json'):seen.update(json.loads(manifest.read_text())['keys'])
while True:
    stamp=int(time.time());basename=f'remote-{stamp}.tar.gz'
    keys=[];files={};terminal=True
    with tarfile.open(out/(basename+'.partial'),'w:gz') as archive:
        sources=dict(registry)
        for group,name in registry.items():
            if group.startswith('live'):
                try:r=json.loads(b''.join(modal.Volume.from_name(name).read_file('resources.json')))
                except FileNotFoundError:continue
                for i,resource in enumerate(r):
                    if resource.get('volume'):sources[f'{group}-worker{i}']=resource['volume']
        for group,name in sources.items():
            vol=modal.Volume.from_name(name);names={e.path for e in vol.iterdir('/')}
            if group in registry and group.startswith(('net','live')) and 'shutdown.json' not in names:terminal=False
            for file in sorted(names):
                if not file.endswith('.json'):continue
                key=f'{name}/{file}'
                mutable=file in ['progress.json','resources.json']
                if key in seen and not mutable:continue
                raw=b''.join(vol.read_file(file));json.loads(raw)
                info=tarfile.TarInfo(f'{group}/{file}');info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
                files[info.name]=hashlib.sha256(raw).hexdigest();keys.append(key)
    (out/(basename+'.partial')).replace(out/basename)
    with tarfile.open(out/basename) as ar:
        for member in ar:assert hashlib.sha256(ar.extractfile(member).read()).hexdigest()==files[member.name]
    data={'archive':basename,'keys':keys,'files':files,'timestamp':stamp}
    (out/f'remote-index-{stamp}.json').write_text(json.dumps(data));os.sync();seen.update(keys)
    if terminal:break
    time.sleep(max(1,1200-(time.time()-stamp)))
