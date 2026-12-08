import concurrent.futures
import json
from pathlib import Path
import sys
import modal

root=Path(__file__).resolve().parents[2]
out=root/'outputs/agentroute_five_experiments'
src=root/'work/five_experiments'
package=root/'work/agentroute_v12/package/agentroute'
app=modal.App.lookup('agentroute-five-experiments',create_if_missing=True)
image=modal.Image.from_registry('vllm/vllm-openai:v0.8.5').entrypoint([]).env({'PYTHONPATH':'/study','HF_HUB_OFFLINE':'1','VLLM_USE_V1':'1','PYTHONUNBUFFERED':'1'})
image=image.add_local_file(src/'private_quality.py','/study/private_quality.py',copy=True)
for name in ['__init__.py','answer_keys.py','evaluation.py','evidence_policy.py','prompts.py']:
    image=image.add_local_file(package/name,'/study/agentroute/'+name,copy=True)
cache=modal.Volume.from_name('agentroute-five-qwen17-pinned')
bootstrap=json.loads((out/'model_bootstrap.json').read_text())
assert modal.Sandbox.from_id(bootstrap['sandbox']).poll()==0
def launch(i):
    dest=out/f'quality_shard_{i}.json'
    if dest.exists():
        return json.loads(dest.read_text())
    volume=modal.Volume.from_name(f'agentroute-five-private-v1-{i}',create_if_missing=True,version=2)
    sb=modal.Sandbox.create('python3','/study/private_quality.py',str(i),'2',app=app,image=image,gpu='L40S',cpu=4,memory=16384,timeout=14400,volumes={'/weights':cache,'/evidence':volume},tags={'study':'five-experiments','role':'private-lookup','shard':str(i)})
    item={'sandbox':sb.object_id,'volume':volume.name,'shard':i}
    dest.write_text(json.dumps(item,indent=2));print(item,flush=True)
    return item
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(launch,range(2)))
