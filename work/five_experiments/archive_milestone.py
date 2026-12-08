"""Export the final milestone in a single verified archive from the checkpoint owner."""
import hashlib,json,tarfile,time,io
from pathlib import Path
import modal
from quality_statistics import analyze
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments';dest=out/'experiment3_verified'
reg=json.loads((out/'checkpoint_owner.json').read_text());sb=modal.Sandbox.from_id(reg['id'])
code="""
from pathlib import Path
import time,tarfile,json,hashlib,os
root=Path('/sources');out=Path('/evidence')
while not (out/'quality-summary.json').exists():time.sleep(15)
tmp=out/'experiment3.tar.gz.partial'
with tarfile.open(tmp,'w:gz') as arc:
    for folder in ('shard0','shard1'):
        for f in sorted((root/folder).glob('*.json')):arc.add(f,arcname=folder+'/'+f.name)
    arc.add(out/'quality-summary.json',arcname='quality-summary.json')
target=out/'experiment3.tar.gz';tmp.replace(target)
(out/'experiment3.sha256').write_text(hashlib.sha256(target.read_bytes()).hexdigest());os.sync()
"""
job=sb.exec('python','-c',code,timeout=14400)
if job.wait():raise RuntimeError(job.stderr.read()[-500:])
v=modal.Volume.from_name(reg['volume']);data=b''.join(v.read_file('experiment3.tar.gz'));expected=b''.join(v.read_file('experiment3.sha256')).decode()
assert hashlib.sha256(data).hexdigest()==expected
dest.mkdir(exist_ok=True);(dest/'experiment3.tar.gz').write_bytes(data)
with tarfile.open(fileobj=io.BytesIO(data)) as arc:
    for item in arc:
        rel=Path(item.name);assert not rel.is_absolute() and '..' not in rel.parts and item.isfile()
        p=dest/rel;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(arc.extractfile(item).read())
stats=analyze(dest);assert stats==json.loads((dest/'quality-summary.json').read_text())
print(json.dumps({'archive_sha256':expected,'statistics':stats}),flush=True)
