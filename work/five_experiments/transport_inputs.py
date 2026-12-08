"""Build the frozen transport input once from retained, verified BBH receipts."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[2]
src=root/'outputs/agentroute_v12_completion/analysis_inputs'
tasks={t['task_id']:t for t in json.loads((src/'campaign.lock.json').read_text())['tasks']}
methods=['cascade','dense','safesieve','card','selforg','agentnet']
data={m:{} for m in methods}
for line in (src/'results_index.jsonl').read_text().splitlines():
    r=json.loads(line);t=tasks[r['task_id']]
    if t['group']=='short_bbh' and t['method'] in methods and t['dataset']=='bbh':
        e=next(e for e in r['evidence'] if e['role']=='raw')
        data[t['method']][t['question_id']]=e
common=sorted(set.intersection(*(set(v) for v in data.values())))[:10]
assert len(common)==10
records={m:[] for m in methods}
for m in methods:
    for q in common:
        e=data[m][q];p=src/'raw'/(e['sha256']+Path(e['path']).suffix)
        raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==e['sha256']
        items=[json.loads(s) for s in raw.splitlines()] if p.suffix=='.jsonl' else json.loads(raw)
        row=next(x for x in (items if isinstance(items,list) else [items]) if x['id']==q and x['method']==m)
        records[m].append(dict(id=q,deliveries=row['deliveries'],source_sha256=e['sha256']))
transport=[t for t in tasks.values() if t['group'] in ('transport_anchors','transport_scaling')]
assert len(transport)==90
out=root/'outputs/agentroute_five_experiments/transport_input.json'
out.write_text(json.dumps(dict(tasks=transport,records=records,rates=json.loads((src/'RATES_FROZEN.json').read_text()))))
print(len(transport),out.stat().st_size)
