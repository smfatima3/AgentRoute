import concurrent.futures,json
from pathlib import Path
import modal
from modal.config import config
root=Path(__file__).resolve().parents[2];src=root/'work/five_experiments';out=root/'outputs/agentroute_five_experiments'
app=modal.App.lookup('agentroute-five-experiments')
gpu=modal.Image.from_registry('vllm/vllm-openai:v0.8.5').entrypoint([]).env({'PYTHONPATH':'/study','HF_HUB_OFFLINE':'1','VLLM_USE_V1':'1','PYTHONUNBUFFERED':'1'})
gpu=gpu.add_local_file(src/'private_quality.py','/study/private_quality.py',copy=True)
for name in ['__init__.py','answer_keys.py','evaluation.py','evidence_policy.py','prompts.py']:
    gpu=gpu.add_local_file(root/'work/agentroute_v12/package/agentroute'/name,'/study/agentroute/'+name,copy=True)
for name in ['fault_panel.py','route_service.py']:gpu=gpu.add_local_file(src/name,'/study/'+name,copy=True)
gpu=gpu.build(app)
cpu=modal.Image.debian_slim(python_version='3.12').pip_install('modal==1.6.2')
for name in ['fault_controller.py','relay.py']:cpu=cpu.add_local_file(src/name,'/opt/'+name,copy=True)
auth=modal.Secret.from_dict({'MODAL_TOKEN_ID':config.get('token_id'),'MODAL_TOKEN_SECRET':config.get('token_secret'),'LIVE_GPU_IMAGE':gpu.object_id})
def launch(mode):
    path=out/f'e4_{mode}.json'
    if path.exists():return
    vol=modal.Volume.from_name('agentroute-e4-controller-'+mode+'-v1',create_if_missing=True,version=2)
    sb=modal.Sandbox.create('python','/opt/fault_controller.py',mode,app=app,image=cpu,volumes={'/evidence':vol},timeout=26000,secrets=[auth])
    reg={'id':sb.object_id,'volume':vol.name};path.write_text(json.dumps(reg));print(reg,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(launch,['ordinary','constrained']))
