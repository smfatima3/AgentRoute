import json,modal
from pathlib import Path
from modal.config import config
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments'
if (out/'provider_checkpoint_owner.json').exists():raise SystemExit('Already registered')
registry={p.stem.replace('transport','net'):json.loads(p.read_text())['volume'] for pattern in ['quality_shard_*.json','transport_?.json','transport_?_retry.json','live_*.json'] for p in out.glob(pattern)}
(out/'checkpoint_sources.json').write_text(json.dumps(registry))
app=modal.App.lookup('agentroute-five-experiments');vol=modal.Volume.from_name('agentroute-five-milestones-v1')
image=modal.Image.debian_slim(python_version='3.12').pip_install('modal==1.6.2').add_local_file(root/'work/five_experiments/provider_checkpoint.py','/opt/worker.py',copy=True).add_local_file(out/'checkpoint_sources.json','/opt/registry.json',copy=True)
image=image.build(app)
old=modal.Sandbox.from_id(json.loads((out/'checkpoint_owner.json').read_text())['id'])
if old.poll() is None:old.terminate(wait=True)
secret=modal.Secret.from_dict({'MODAL_TOKEN_ID':config.get('token_id'),'MODAL_TOKEN_SECRET':config.get('token_secret')})
sb=modal.Sandbox.create('python','/opt/worker.py',app=app,image=image,cpu=1,memory=1536,volumes={'/evidence':vol},secrets=[secret],timeout=31000)
(out/'provider_checkpoint_owner.json').write_text(json.dumps({'id':sb.object_id,'volume':vol.name}))
print(sb.object_id)
