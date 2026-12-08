"""Inspect the registered workers and export closed summaries without allocating resources."""
import concurrent.futures,json,time
from pathlib import Path
import modal
out=Path(__file__).resolve().parents[2]/'outputs/agentroute_five_experiments'
def inspect(f):
    r=json.loads(f.read_text());v=modal.Volume.from_name(r['volume']);entries=list(v.iterdir('/'));names={x.path for x in entries};s=modal.Sandbox.from_id(r.get('id',r.get('sandbox')))
    row={'owner':f.stem,'exit':s.poll(),'entries':len(names),'volume':r['volume']}
    for name in ['progress.json','failure.json','validation.json','resources.json','latest.json','quality-summary.json','complete.json']:
        if name in names:
            raw=b''.join(v.read_file(name));d=json.loads(raw);local=out/'observations'/f.stem;local.mkdir(exist_ok=True,parents=True);(local/name).write_bytes(raw)
            if name=='progress.json':row['transport_count']=len(d['accepted'])
            elif name=='failure.json':row['failure']=d
            elif name=='validation.json':row['latency_increment']=d['added_ms']
            elif name=='resources.json':row['resources']=d
            elif name=='quality-summary.json':row['quality_summary']=True
    if f.stem.startswith('quality_shard'):row['questions_seeds_methods']=sum(name[0].isdigit() for name in names)
    return row
def status():
    files=[f for pattern in ['quality_shard_*.json','transport_?.json','transport_?_retry.json','live_*.json','e4_*.json','e5-*.json','provider_checkpoint_owner.json'] for f in out.glob(pattern)]
    with concurrent.futures.ThreadPoolExecutor(12) as pool:rows=list(pool.map(inspect,files))
    result={'observed':time.time(),'rows':rows};(out/'STATUS.json').write_text(json.dumps(result,indent=2));return rows
if __name__=='__main__':print(json.dumps(status()))
