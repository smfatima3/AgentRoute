import json
from pathlib import Path
import time
import modal

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/qwen3_1_7b_v8_comparison'
SESSION=OUT/'runs/20261028T015126-28f18be8/session.json'
volume=modal.Volume.from_name('agentroute-codex-1-7b-v8')
def readj(name):return json.loads(b''.join(volume.read_file(name)))

prefix='project/checkpoints/Qwen3-1.7B/mmlu/'
entries=list(volume.iterdir(prefix,recursive=True))
diagnostics=[]
for e in entries:
    if '/card/iteration_' in e.path and e.path.endswith('.json'):
        diagnostics.append(readj(e.path)['optimizer_diagnostics'])
status={'card':{'iterations':len(diagnostics),
    'batches_with_weight_updates':sum(d['weights_changed'] for d in diagnostics),
    'batches_with_nonzero_gradients':sum(d['gradient_l1']>0 for d in diagnostics)}}
agent_paths=sorted(e.path for e in entries if '/agentnet/train_' in e.path and e.path.endswith('.json'))
status['agentnet_recent_training']=[]
for path in agent_paths[-3:]:
    r=readj(path)
    status['agentnet_recent_training'].append({k:r.get(k) for k in ['id','status','llm_calls','total_online_tokens','format_ok','embedding_wall_s']})
(OUT/'live_training_diagnostics.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
print(json.dumps(status),flush=True)
# Check only the sandboxes recorded for this operation after the launcher finishes cleanup.
for _ in range(300):
    record=json.loads(SESSION.read_text(encoding='utf-8'))
    if record.get('export_status') in ['verified','pending_recovery','not_created'] and 'experiment_status' in record:
        resources={}
        for name in ['gpu_sandbox','cpu_sandbox']:
            sb=modal.Sandbox.from_id(record[name])
            resources[name]={'id':record[name],'exit_code':sb.poll()}
        if all(r['exit_code'] is not None for r in resources.values()):
            (OUT/'resource_status.json').write_text(json.dumps(resources,indent=2)+'\n',encoding='utf-8')
            print('RESOURCE_STATUS '+json.dumps(resources),flush=True)
            break
    time.sleep(45)
else:raise SystemExit('Resource check did not reach completion within its monitoring window')
