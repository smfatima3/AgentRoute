"""Archive new E4/E5 volumes with the existing provider checkpoint writer."""
import json,modal
from pathlib import Path
from modal.config import config
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments'
reg=out/'e45_checkpoint_owner.json'
if reg.exists():raise SystemExit('E4/E5 checkpoint owner already exists')
sources={f'live-e4-{mode}':json.loads((out/f'e4_{mode}.json').read_text())['volume'] for mode in ('ordinary','constrained')}
sources['e5-private']=json.loads((out/'e5-interrupt.json').read_text())['volume']
registry=out/'E45_CHECKPOINT_SOURCES.json';registry.write_text(json.dumps(sources,indent=2))
app=modal.App.lookup('agentroute-five-experiments')
img=modal.Image.debian_slim(python_version='3.12').pip_install('modal==1.6.2').add_local_file(root/'work/five_experiments/provider_checkpoint.py','/opt/worker.py',copy=True).add_local_file(registry,'/opt/registry.json',copy=True)
vol=modal.Volume.from_name('agentroute-e45-checkpoints-v1',create_if_missing=True,version=2)
auth=modal.Secret.from_dict({'MODAL_TOKEN_ID':config.get('token_id'),'MODAL_TOKEN_SECRET':config.get('token_secret')})
sb=modal.Sandbox.create('python','/opt/worker.py',app=app,image=img,volumes={'/evidence':vol},timeout=26000,cpu=.5,memory=1024,secrets=[auth])
reg.write_text(json.dumps({'id':sb.object_id,'volume':vol.name}))
