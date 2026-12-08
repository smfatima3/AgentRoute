import json,time
from pathlib import Path
import modal
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments';src=root/'work/five_experiments'
app=modal.App.lookup('agentroute-five-experiments')
reg=json.loads((out/'quality_shard_0.json').read_text())
img=modal.Image.from_registry('vllm/vllm-openai:v0.8.5').entrypoint([]).env({'PYTHONPATH':'/study','HF_HUB_OFFLINE':'1','VLLM_USE_V1':'1','PYTHONUNBUFFERED':'1'})
for name in ['__init__.py','answer_keys.py','evaluation.py','evidence_policy.py','prompts.py']:
    img=img.add_local_file(root/'work/agentroute_v12/package/agentroute'/name,'/study/agentroute/'+name,copy=True)
for name in ['private_quality.py','quality_statistics.py','reproduce_private.py']:
    img=img.add_local_file(src/name,'/study/'+name,copy=True)
img=img.add_local_file(out/'experiment3_verified/experiment3.tar.gz','/study/experiment3.tar.gz',copy=True)
vol=modal.Volume.from_name('agentroute-e5-private-reproduction-v1',create_if_missing=True,version=2)
for phase,wanted in [('interrupt',75),('resume',0)]:
    p=out/f'e5-{phase}.json'
    if p.exists():sb=modal.Sandbox.from_id(json.loads(p.read_text())['id'])
    else:
        sb=modal.Sandbox.create('python3','/study/reproduce_private.py',phase,app=app,image=img,gpu='L40S',cpu=4,memory=16384,volumes={'/weights':modal.Volume.from_name('agentroute-five-qwen17-pinned'),'/evidence':vol},timeout=1200)
        p.write_text(json.dumps(dict(id=sb.object_id,volume=vol.name)))
    sb.wait()
    if sb.poll()!=wanted:raise RuntimeError(sb.stderr.read()[-1000:])
(out/'E5_PRIVATE_VERIFICATION.json').write_bytes(b''.join(vol.read_file('verification.json')))
