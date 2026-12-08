"""Verify the frozen private-information matrix and compute paired question-level intervals."""
import collections,itertools,json,random,sys
from pathlib import Path

def analyze(root):
    rows={}
    for path in root.glob('shard*/*.json'):
        r=json.loads(path.read_text())
        if 'correct' not in r:continue
        key=(r['question'],r['seed'],r['method'])
        if key in rows:raise ValueError(f'Duplicate {key}')
        assert len(r['initial'])==len(r['revised'])==r['agents']==4
        rows[key]=r
    methods=['cascade','dense','no_comm','random_matched','no_dissent_filter','no_grouping','centralized']
    seeds=[17,29,43];questions=list(range(48))
    expected=set(itertools.product(questions,seeds,methods))
    if expected!=set(rows):raise ValueError(f'{len(expected-set(rows))} missing')
    def effect(q,other):
        return sum(int(rows[q,s,'cascade']['correct'])-int(rows[q,s,other]['correct']) for s in seeds)/len(seeds)
    result={}
    for method in methods:
        subset=[r for (q,s,m),r in rows.items() if m==method]
        rng=random.Random(817);d=[effect(q,method) for q in questions]
        boot=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
        result[method]=dict(n_questions=48,n_runs=len(subset),correct=sum(r['correct'] for r in subset),first_worker_correct=sum(r['first_worker_correct'] for r in subset),agentroute_accuracy_difference=sum(d)/48,paired_question_bootstrap_95=[boot[249],boot[9749]],mean_tokens=sum(w['input_tokens']+w['output_tokens'] for r in subset for w in r['initial']+r['revised'])/len(subset))
    pvalues={}
    for m in methods:
        subset=[r for (q,s,name),r in rows.items() if name==m]
        initial_loss=eligible=both=recipients=0
        for r in subset:
            needed={i for i,a in enumerate(r['initial']) if 'Your record: The' in a['prompt']}
            assert len(needed)==2
            for route in r['routes']:
                both+=needed.issubset({route['to'],*route['senders']})
                recipients+=1
            hits=r['gold'] in r['vote']['initial_answers']
            eligible+=hits;initial_loss+=hits and not r['correct']
        result[m].update(initial_correct_candidate_lost=initial_loss,had_initial_correct_candidate=eligible,
                         recipients_with_paths_from_both_clue_owners=both,recipients=recipients)
        if m=='cascade':continue
        delta=[effect(q,m) for q in questions]
        rng=random.Random(991);obs=abs(sum(delta))
        pvalues[m]=(1+sum(abs(sum(x*rng.choice([-1,1]) for x in delta))>=obs-1e-12 for _ in range(10000)))/10001
    prev=0
    for rank,m in enumerate(sorted(pvalues,key=pvalues.get)):
        prev=max(prev,min(1,pvalues[m]*(len(pvalues)-rank)))
        result[m].update(cluster_sign_flip_p=pvalues[m],holm_p=prev)
    return result
if __name__=='__main__':
    path=Path(sys.argv[1]);(path/'quality-summary.json').write_text(json.dumps(analyze(path),indent=2))
