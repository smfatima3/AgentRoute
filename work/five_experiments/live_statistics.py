"""Read only closed systems cells; keep replica, condition, failures and denominators."""
import json,math,statistics,concurrent.futures
from pathlib import Path
import modal
out=Path(__file__).resolve().parents[2]/'outputs/agentroute_five_experiments/live_results'
def quantile(xs,p):
    return sorted(xs)[math.ceil(len(xs)*p)-1] if xs else None
def one(key):
    mode,rep=key;v=modal.Volume.from_name(f'agentroute-live-{mode}-r{rep}-v1')
    rows=[]
    for e in v.iterdir('/'):
        if not e.path.startswith('cell-') or not e.path.endswith('.json'):continue
        dest=out/mode/str(rep)/e.path;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            raw=b''.join(v.read_file(e.path));data=json.loads(raw)
            assert len(raw)==e.size and data['offered']==len(data['events'])
            temp=dest.with_suffix('.tmp');temp.write_bytes(raw);temp.replace(dest)
        cell=json.loads(dest.read_text());events=cell['events']
        ok=[x for x in events if 'finish' in x];lat=[x['finish']-x['scheduled'] for x in ok]
        all_routes=[route for x in ok for route in x['routes']]
        rows.append(dict(mode=mode,rep=rep,n=cell['n'],method=cell['method'],arrival_rate=cell['rate'],offered=cell['offered'],completed=len(ok),dropped=sum(bool(x.get('dropped')) for x in events),error=sum('error' in x for x in events),correct=sum(x['correct'] for x in ok),goodput_per_s=sum(y<=10 for y in lat)/64,correct_within_slo_per_s=sum(x['correct'] and x['finish']-x['scheduled']<=10 for x in ok)/64,completed_p95_s=quantile(lat,.95),delivery_count=sum(len(r['deliveries']) for r in all_routes),relay_http_payload_bytes_both_directions=sum(2*d['bytes_each_way'] for r in all_routes for d in r['deliveries']),route_thread_cpu_ns=sum(r['cpu_ns'] for r in all_routes),input_tokens=sum(w['tokens']['prompt_tokens'] for x in ok for w in x['initial']+x['latest']),output_tokens=sum(w['tokens']['completion_tokens'] for x in ok for w in x['initial']+x['latest'])))
    return rows
def main():
    root=out.parent
    jobs=[]
    for mode in ('ordinary','constrained'):
        reg=json.loads((root/f'live_{mode}.json').read_text())
        resources=json.loads(b''.join(modal.Volume.from_name(reg['volume']).read_file('resources.json')))
        jobs.extend((mode,i) for i in range(sum(r['role']=='gpu' for r in resources)))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:rows=sum(pool.map(one,jobs),[])
    out.mkdir(exist_ok=True);(out/'cells.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),'closed cells out of 270')
if __name__=='__main__':main()
