"""Recompute stored statistics from actual rows without model or cloud calls."""
import collections,json,math,sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    root=Path(read(OUT/'latest_run.json')['session']).parent/'raw_export/project'
    sys.path.insert(0,str(root))
    from agentroute.compact_stats import paired
    groups=collections.defaultdict(list)
    for p in list((root/'results').glob('*/*.json'))+list((root/'recovery/v2/interrupted_first_attempts').glob('*.json')):
        r=read(p)
        if r.get('phase')=='primary' and 'quality' in r:groups[r['method']].append(r)
    stored=read(root/'results/primary_statistics.json'); ar={r['id']:r for r in groups['cascade']}; ps={}; checks={}
    for method,rows in groups.items():
        assert len({r['id'] for r in rows})==len(rows)
        n=len(rows); k=sum(r['quality'] for r in rows);s=stored['summaries'][method]
        assert n==s['n'] and k==s['correct'] and math.isclose(k/n,s['accuracy'])
        z=1.959963984540054; denom=1+z*z/n; center=(k/n+z*z/(2*n))/denom; half=z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/denom
        assert np.allclose([center-half,center+half],s['accuracy_wilson_ci95'],rtol=1e-5,atol=1e-6)
        checks[method]={'n':n,'correct':int(k),'summary_recalculation':'passed'}
        if method=='cascade':continue
        ids=sorted({r['id'] for r in rows}&set(ar)); byid={r['id']:r for r in rows};x=[ar[i] for i in ids];y=[byid[i] for i in ids]
        gains=sum(a['quality']==1 and b['quality']==0 for a,b in zip(x,y)); harms=sum(a['quality']==0 and b['quality']==1 for a,b in zip(x,y))
        p=float(binomtest(gains,gains+harms).pvalue) if gains+harms else 1.;ps[method]=p;t=stored['paired'][method]
        assert (gains,harms)==(t['gains'],t['harms']) and math.isclose(p,t['exact_mcnemar_p'])
        recomputed=paired(x,y)
        for key in ['difference','paired_conservative_ci95','paired_stratified_bootstrap_ci95','token_saving','token_saving_paired_stratified_ci95']:
            if key in recomputed:assert np.allclose(recomputed[key],t[key],rtol=1e-10,atol=1e-12),(method,key)
        checks[method].update(matched_questions=len(ids),exact_test='passed',bootstrap_draws=10000,bootstrap_reproduction='passed')
    maximum=0
    for i,method in enumerate(sorted(ps,key=ps.get)):
        maximum=max(maximum,min(1,(7-i)*ps[method]));assert math.isclose(maximum,stored['paired'][method]['holm_p'])
    result={'checks':checks,'holm_family_size':7,'status':'passed','scope':'Independent count/Wilson/exact-test checks plus deterministic replay of frozen bootstrap implementation; not independent third-party validation.'}
    (OUT/'STATISTICAL_REPRODUCTION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
