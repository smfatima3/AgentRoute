import json,modal
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments';src=root/'work/five_experiments'
app=modal.App.lookup('agentroute-five-experiments')
p=out/'checkpoint_owner.json'
if p.exists():raise SystemExit('Checkpoint owner already registered')
mount={'/evidence':modal.Volume.from_name('agentroute-five-milestones-v1',create_if_missing=True,version=2)}
for pat,short in [('quality_shard_*','shard'),('transport_?.json','net'),('transport_?_retry.json','netretry'),('live_*.json','live')]:
    for i,f in enumerate(sorted(out.glob(pat))):
        reg=json.loads(f.read_text());mount[f'/sources/{short}{i}']=modal.Volume.from_name(reg['volume'])
image=modal.Image.debian_slim(python_version='3.12')
for name in ['quality_statistics.py','cloud_checkpoint.py']:image=image.add_local_file(src/name,'/opt/'+name,copy=True)
sb=modal.Sandbox.create('python','/opt/cloud_checkpoint.py',app=app,image=image,volumes=mount,cpu=.25,memory=768,timeout=31000)
p.write_text(json.dumps(dict(id=sb.object_id,volume=mount['/evidence'].name)));print(sb.object_id)
