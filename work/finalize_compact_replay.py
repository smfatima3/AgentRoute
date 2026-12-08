"""Verify and combine only saved repetitions; no cloud calls or new experiments."""
import collections, hashlib, json, math
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent; OUT=BASE/'outputs/agentroute_compact_v11'; TRANS=OUT/'transport'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    previous=read(TRANS/'completed_scaling_cells.json')
    root=OUT/'salvage_20261030/transport_162730_host0/host/replay'
    protocol=read(root/'protocol.json')
    assert protocol['bundle_sha256']==previous['source_bundle_sha256'] and protocol['rates']==previous['rates']
    paths={k:Path(v['source_path']) for k,v in previous['cells'].items()}
    for name,path in paths.items():
        assert sha(path)==previous['cells'][name]['summary_sha256'],name
    for path in sorted((root/'cells').glob('*/summary.json')):
        if path.parent.name in paths:
            assert sha(path)==sha(paths[path.parent.name]),'Conflicting repeated cell'
        paths[path.parent.name]=path
    combined=[]; checks=[]
    expected={f'n{s["n"]}_{s["method"]}_{s["mode"]}_{s["load"]}_rep{s["rep"]}':s for s in protocol['cells']}
    for name,path in sorted(paths.items()):
        item=read(path); spec=expected[name]; rates=protocol['rates'][f'{spec["n"]}/{spec["mode"]}']
        assert item['offered_qps']==rates[spec['load']]
        assert (item['method'],item['agents'],item['mode'],item['repetition'])==(spec['method'],spec['n'],spec['mode'],spec['rep'])
        requests=read(path.parent/'requests.json'); steady=[r for r in requests if r['window']=='steady']
        assert len({r['index'] for r in requests})==len(requests)
        counts=collections.Counter(r['status'] for r in steady)
        assert len(steady)==item['scheduled_arrivals']
        for status,field in [('ok','completed_cohort'),('error','failed_cohort'),('admission_drop','admission_drops')]:assert counts[status]==item[field]
        assert sum(counts.values())==item['completed_cohort']+item['failed_cohort']+item['admission_drops']
        qps=sum(r['status']=='ok' and r['latency_s']<=item['delivery_slo_s'] for r in steady)/item['steady_s']
        assert math.isclose(qps,item['delivery_slo_cohort_qps'])
        events=[json.loads(line) for line in (path.parent/'deliveries.jsonl').read_text().splitlines() if line]
        assert len(events)==item['attempted_deliveries'] and len({r['id'] for r in events})==len(events)
        assert sum(e['status']=='ok' for e in events)==item['messages_acknowledged']
        assert sum(e['request_body_bytes'] for e in events)==item['http_attempted_request_body_bytes']
        assert sum(e.get('ack_body_bytes') or 0 for e in events)==item['ack_observed_body_bytes']
        observed=[b['utc_unix_s']-a['utc_unix_s'] for a,b in zip(item['host_before'],item['host_after'])]
        assert min(observed)>=item['warmup_s']+item['steady_s']-.5, (name,observed)
        item.update(source_scope='development_scaling',source_path=str(path),source_summary_sha256=sha(path),cell_name=name)
        combined.append(item); checks.append({'cell':name,'requests':len(requests),'deliveries':len(events),'observed_host_intervals_s':observed,'checks':'passed'})
    missing=sorted(set(expected)-set(paths))
    partial=[str(p) for p in (root/'cells').iterdir() if p.is_dir() and not (p/'summary.json').exists()]
    save(TRANS/'COMBINED_SUMMARIES.json',combined)
    save(TRANS/'REPLAY_AUDIT.json',{'completed_scaling_repetitions':len(combined),'planned_scaling_repetitions':72,'completed_baseline_anchors':0,'planned_baseline_anchors':18,
         'missing_scaling_repetitions':missing,'partial_directories':partial,'checks':checks,
         'scope':'Committed raw requests and delivery events reconciled against summaries. Partial runs and feasibility remain archived but are not completed repetitions.',
         'new_compute_allocated':False,'stopping_reason':'Final transport controller failed; original compute window expired. No new hosts were launched.'})
    print(json.dumps({'scaling':len(combined),'scaling_missing':len(missing),'anchors':0,'partial_directories':len(partial)}))
if __name__=='__main__':main()
