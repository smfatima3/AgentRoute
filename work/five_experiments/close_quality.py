import json,modal,time
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments'
r=json.loads((out/'checkpoint_owner.json').read_text())
vol=modal.Volume.from_name(r['volume'])
app=modal.App.lookup('agentroute-five-experiments')
image=modal.Image.debian_slim(python_version='3.12').add_local_file(root/'work/five_experiments/quality_statistics.py','/opt/quality_statistics.py',copy=True)
mount={'/evidence':vol,**{f'/sources/shard{i}':modal.Volume.from_name(f'agentroute-five-private-v1-{i}') for i in (0,1)}}
code="""
import sys,os,json,hashlib,tarfile
from pathlib import Path
sys.path.insert(0,'/opt')
from quality_statistics import analyze
root=Path('/sources');dest=Path('/evidence')
stats=analyze(root);(dest/'quality-summary.json').write_text(json.dumps(stats,indent=2))
with tarfile.open(dest/'experiment3.tar.gz','w:gz') as arc:
    for f in sorted(root.glob('shard*/*.json')):arc.add(f,arcname=str(f.relative_to(root)))
    arc.add(dest/'quality-summary.json',arcname='quality-summary.json')
(dest/'experiment3.sha256').write_text(hashlib.sha256((dest/'experiment3.tar.gz').read_bytes()).hexdigest());os.sync()
"""
sb=modal.Sandbox.create('python','-c',code,app=app,image=image,volumes=mount,cpu=1,memory=1024,timeout=240)
(out/'quality_finalizer.json').write_text(json.dumps({'id':sb.object_id,'volume':vol.name}))
sb.wait();assert sb.poll()==0,sb.stderr.read()
s=(root/'work/five_experiments/archive_milestone.py').read_text()
exec(s[:s.index('job=sb.exec')]+s[s.index("v=modal.Volume.from_name(reg"):])
