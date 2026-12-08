"""Matched systems estimates, emitted only after the frozen 270-cell panel closes."""
import collections,itertools,json,statistics
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'outputs/agentroute_five_experiments'
def paired(data,mode,n,rate,other,metric):
    delta=[]
    for rep in range(3):
        a=data[mode,rep,n,rate,'cascade'][metric];b=data[mode,rep,n,rate,other][metric]
        if a is None or b is None:return None
        delta.append(a-b)
    mean=statistics.mean(delta)
    null=[sum(s*v for s,v in zip(signs,delta))/3 for signs in itertools.product((-1,1),repeat=3)]
    return dict(mean_difference=mean,by_repetition=delta,range=[min(delta),max(delta)],paired_sign_flip_p=sum(abs(x)>=abs(mean)-1e-12 for x in null)/8)
def main():
    cells=json.loads((out/'live_results/cells.json').read_text())
    data={(r['mode'],r['rep'],r['n'],r['arrival_rate'],r['method']):r for r in cells}
    expected=set(itertools.product(['ordinary','constrained'],range(3),[4,8,16],[.125,.5,2],['dense','no_comm','centralized','random_matched','cascade']))
    if len(cells)!=len(expected) or set(data)!=expected:raise SystemExit(f'Panel still open: {len(expected-set(data))} missing')
    for r in data.values():
        assert r['offered']==r['completed']+r['dropped']+r['error']
        r['correct_per_offered']=r['correct']/r['offered'];r['lost_fraction']=(r['error']+r['dropped'])/r['offered']
    metrics=['correct_per_offered','goodput_per_s','correct_within_slo_per_s','completed_p95_s','lost_fraction','relay_http_payload_bytes_both_directions','input_tokens','output_tokens','route_thread_cpu_ns']
    results=[]
    for mode,n,rate,other in itertools.product(['ordinary','constrained'],[4,8,16],[.125,.5,2],['dense','no_comm','centralized','random_matched']):
        results.append(dict(mode=mode,agents=n,rate=rate,other=other,contrasts={m:paired(data,mode,n,rate,other,m) for m in metrics}))
    report=dict(cells=270,comparisons=results,units='repeat window with matched hardware class and scheduling configuration; three GPU allocations per link mode share its region pair and relay',limitations=['p95 conditional on completion','Only three repetitions per system contrast; sign-flip resolution limited. Show each contrast and replication range.','Per-stage GPU prefill, GPU-memory attribution, worker idle and kernel queue-depth require separate instrumentation; combined counters do not uniquely identify bottlenecks.','Summed HTTP body bytes cover the peer relay. Wire headers, model traffic and local selector activity have distinct boundaries.','External adapted baselines are covered by the earlier quality study and transport replay only.'])
    (out/'E12_LIVE_PAIRED.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
