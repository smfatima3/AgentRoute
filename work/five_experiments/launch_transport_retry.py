import concurrent.futures,json,os
from pathlib import Path
import modal
from modal.config import config
root=Path(__file__).resolve().parents[2]
out=root/'outputs/agentroute_five_experiments'
app=modal.App.lookup('agentroute-five-experiments')
image=modal.Image.debian_slim(python_version='3.12').pip_install('modal==1.6.2')
for p,d in [(root/'work/five_experiments/transport_controller_retry.py','/opt/controller.py'),(root/'work/agentroute_v12/physical_node.py','/opt/node.py'),(out/'transport_input.json','/opt/tasks.json')]:
    image=image.add_local_file(p,d,copy=True)
secret=modal.Secret.from_dict({k:config.get(k.lower().removeprefix('modal_')) for k in ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET')})
def launch(rep):
    p=out/f'transport_{rep}_retry.json'
    if p.exists():return
    prior=json.loads((out/f'transport_{rep}.json').read_text());assert modal.Sandbox.from_id(prior['id']).poll() is not None
    assert 'failure.json' in [x.path for x in modal.Volume.from_name(prior['volume']).iterdir('/')]
    vol=modal.Volume.from_name(f'agentroute-five-transport-rep-{rep}-retry',create_if_missing=True,version=2)
    sb=modal.Sandbox.create('python','/opt/controller.py',str(rep),'retry',app=app,image=image,secrets=[secret],volumes={'/evidence':vol},timeout=30000,memory=1024,cpu=.5)
    reg=dict(id=sb.object_id,volume=vol.name,repetition=rep);p.write_text(json.dumps(reg));print(reg,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(launch,[1,2]))
