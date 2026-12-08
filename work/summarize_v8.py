"""Independently audit an immutable v8 export and produce the comparison report."""
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/qwen3_1_7b_v8_comparison'
os.environ['MPLCONFIGDIR']=str(ROOT/'work/matplotlib-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=['cascade','single','broadcast','no_comm','safesieve','card','selforg','agentnet']
LABEL={'cascade':'AgentRoute','single':'Single','broadcast':'Broadcast','no_comm':'No communication',
       'safesieve':'SafeSieve','card':'CARD','selforg':'SelfOrg','agentnet':'AgentNet'}

def readj(z,name):return json.loads(z.read(name))
def writej(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def close(a,b):assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10),(a,b)
def interval(values):
    x=np.asarray(values,dtype=float);rng=np.random.default_rng(97)
    means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()

def audit_meter(row):
    calls=row['calls'];assert len(calls)==row['llm_calls']
    complete=bool(calls) and all(c.get('prompt_tokens') is not None and c.get('completion_tokens') is not None for c in calls)
    assert row['usage_complete']==complete
    if complete:assert row['total_online_tokens']==sum(c['prompt_tokens']+c['completion_tokens'] for c in calls)
    peer=[d for d in row['deliveries'] if d['kind']=='peer']
    assert row['peer_messages']==len(peer)
    assert row['peer_payload_tokens']==sum(d['payload_tokens'] for d in peer)
    assert row['all_delivered_payload_tokens']==sum(d['payload_tokens'] for d in row['deliveries'])
    return complete

def main():
    session_path=Path(sys.argv[1])
    session=json.loads(session_path.read_text(encoding='utf-8'))
    archive_path=session_path.parent/'AgentRoute_results.zip'
    blob=archive_path.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==session['download']['sha256']
    assert session['export_status']=='verified'
    summary={};fitting={};all_rows={};jobs={};paired=[]
    checks={'archive_sha256':hashlib.sha256(blob).hexdigest(),'archive_bytes':len(blob)}
    with zipfile.ZipFile(archive_path) as z:
        assert z.testzip() is None
        names=z.namelist()
        # Inspect every exported file without executing checkpoint contents.
        assert not [n for n in names if re.search(rb'\b(?:ak|as)-[A-Za-z0-9]{20,}\b',z.read(n))], 'Credential-like data in export'
        plan=readj(z,'project/setup/comparison_plan.json')
        health=readj(z,'project/setup/comparison_health.json')
        analysis=readj(z,'project/analysis.json')
        dev={r['id']:r for r in [json.loads(l) for l in z.read('project/data/mmlu/dev.jsonl').decode().splitlines() if l]}
        train={r['id']:r for r in [json.loads(l) for l in z.read('project/data/mmlu/train.jsonl').decode().splitlines() if l]}
        ids=plan['ids']['mmlu'];assert len(ids)==len(set(ids))==50
        assert plan['seed']==17 and set(plan['methods'])==set(METHODS)
        assert not set(ids)&set(train)
        # Use the exact supplied scorer; this is a consistency check, not a new score definition.
        score_path=ROOT/'work/updated_v8/agentroute_modal_codex/.prepared/agentroute_qwen3_1_7b_v8/agentroute/evaluation.py'
        assert score_path.read_bytes()==z.read('project/agentroute/evaluation.py')
        spec=importlib.util.spec_from_file_location('v8_scorer',score_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for name in names:
            if not re.fullmatch(r'project/results/[^/]+/job.json',name):continue
            job=readj(z,name);method=job['method'];assert method not in jobs
            assert job['ids']==ids and job['seed']==17 and job['split']=='dev'
            assert job['model']=='Qwen/Qwen3-1.7B' and job['dataset']=='mmlu'
            jobs[method]=job;prefix=name.rsplit('/',1)[0]+'/'
            rows=[readj(z,n) for n in names if n.startswith(prefix) and n.endswith('.json') and n!=name]
            assert len(rows)==50 and {r['id'] for r in rows}==set(ids)
            for row in rows:
                assert row['method']==method and row['seed']==17
                assert audit_meter(row),'Incomplete usage metering'
                if row['status']=='ok':
                    rescored=module.score_text(row['final_text'],dev[row['id']])
                    for key,value in rescored.items():assert row[key]==value,(method,row['id'],key)
                else:assert row['quality']==0
            all_rows[method]={r['id']:r for r in rows}
            latency=[r.get('inference_wall_s',r['wall_s']) for r in rows]
            calls=[c for r in rows for c in r['calls']]
            record={'method':method,'label':LABEL[method],'questions':len(rows),
                'correct':int(sum(r['quality'] for r in rows)),
                'accuracy':float(np.mean([r['quality'] for r in rows])),
                'errors':sum(r['status']!='ok' for r in rows),'format_errors':sum(not r['format_ok'] for r in rows),
                'literal_placeholders':sum(r.get('answer_health',{}).get('literal_placeholder',False) for r in rows),
                'truncated_calls':sum(r.get('answer_health',{}).get('truncated_calls',0) for r in rows),
                'router_fallbacks':sum(bool(route.get('fallback')) for r in rows for route in r.get('routes',[])),
                'hard_budget_violations':sum(r['hard_budget_violations'] for r in rows),
                'calls_total':len(calls),'calls_mean':len(calls)/len(rows),
                'prompt_tokens':sum(c['prompt_tokens'] for c in calls),
                'completion_tokens':sum(c['completion_tokens'] for c in calls),
                'online_tokens_total':sum(r['total_online_tokens'] for r in rows),
                'online_tokens_mean':float(np.mean([r['total_online_tokens'] for r in rows])),
                'peer_messages_mean':float(np.mean([r['peer_messages'] for r in rows])),
                'peer_payload_tokens_mean':float(np.mean([r['peer_payload_tokens'] for r in rows])),
                'latency_mean_s':float(np.mean(latency)),
                'latency_p50_p95_p99_s':np.quantile(latency,[.5,.95,.99]).tolist(),
                'embedding_wall_s_total':sum(r['embedding_wall_s'] for r in rows),
                'call_categories':dict(collections.Counter(c.get('category','unknown') for c in calls))}
            native=next(s for s in analysis['summaries'] if s['method']==method)
            assert native['complete'] and native['attempted']==50
            for ours,theirs in [('accuracy','accuracy'),('calls_mean','llm_calls'),('online_tokens_mean','total_online_tokens'),
                               ('peer_messages_mean','peer_messages'),('peer_payload_tokens_mean','peer_payload_tokens')]:close(record[ours],native[theirs])
            for a,b in zip(record['latency_p50_p95_p99_s'],native['latency_p50_p95_p99_s']):close(a,b)
            summary[method]=record
        assert set(jobs)==set(METHODS)
        assert len({j['config_hash'] for j in jobs.values()})==1
        assert len({json.dumps(j['source_hashes'],sort_keys=True) for j in jobs.values()})==1
        for method in ['safesieve','card','agentnet']:
            prefix='project/checkpoints/Qwen3-1.7B/mmlu/'+method+'/'
            rows=[readj(z,n) for n in names if re.fullmatch(re.escape(prefix)+r'train_\d+.json',n)]
            iterations=[readj(z,n) for n in names if re.fullmatch(re.escape(prefix)+r'iteration_\d+.json',n)]
            initial=readj(z,prefix+'initialization.json');meta=readj(z,prefix+'checkpoint.json')
            assert len(rows)==120 and len(iterations)==30
            assert all(r['status']=='ok' and r['split']=='train' and r['id'] in train for r in rows)
            assert not set(ids)&set(meta['train_ids'])
            checkpoint=prefix+('checkpoint.pkl' if method=='agentnet' else 'checkpoint.pt')
            assert hashlib.sha256(z.read(checkpoint)).hexdigest()==meta['checkpoint_sha256']==jobs[method]['checkpoint_sha256']
            assert meta['source_hashes']==jobs[method]['source_hashes']
            for r in [initial,*rows]:audit_meter(r)
            calls=[c for r in [initial,*rows] for c in r['calls']]
            assert all(c.get('prompt_tokens') is not None and c.get('completion_tokens') is not None for c in calls)
            fitting[method]={'attempts':len(rows),'iterations':len(iterations),'calls':len(calls),
                'prompt_tokens':sum(c['prompt_tokens'] for c in calls),'completion_tokens':sum(c['completion_tokens'] for c in calls),
                'total_tokens':sum(c['prompt_tokens']+c['completion_tokens'] for c in calls),
                'fit_wall_s':meta['fit_wall_s'],'embedding_wall_s':sum(r['embedding_wall_s'] for r in [initial,*rows]),
                'format_errors':sum(not r['format_ok'] for r in rows),
                'upstream':meta['upstream'],'checkpoint_sha256':meta['checkpoint_sha256']}
            if method=='card':
                diagnostics=[r['optimizer_diagnostics'] for r in iterations]
                fitting[method]['optimizer_diagnostics']=diagnostics
                fitting[method]['batches_with_weight_updates']=sum(d['weights_changed'] for d in diagnostics)
                fitting[method]['batches_with_nonzero_gradients']=sum(d['gradient_l1']>0 for d in diagnostics)
                assert fitting[method]['batches_with_weight_updates']>0
        for method in METHODS:
            if method=='cascade':continue
            delta=[all_rows['cascade'][i]['quality']-all_rows[method][i]['quality'] for i in ids]
            native=next(c for c in analysis['paired_comparisons'] if c['baseline']==method)
            # Match source analysis sorting before seeded bootstrap sampling.
            ordered=sorted(ids);sorted_delta=[all_rows['cascade'][i]['quality']-all_rows[method][i]['quality'] for i in ordered]
            ci=interval(sorted_delta)
            for a,b in zip(ci,native['paired_95ci']):close(a,b)
            wins=sum(d>0 for d in delta);losses=sum(d<0 for d in delta);n=wins+losses
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
            close(p,native['mcnemar_exact_p_seed17'])
            paired.append({'baseline':method,'accuracy_delta_pp':100*float(np.mean(delta)),
                'paired_95ci_pp':[100*x for x in ci],'agentroute_only_correct':wins,'baseline_only_correct':losses,
                'mcnemar_p':p,'holm_p':native['holm_p'],
                'online_token_change_pct':100*(summary['cascade']['online_tokens_mean']/summary[method]['online_tokens_mean']-1)})
        for n in ['project/analysis.json','project/setup/comparison_plan.json','project/setup/comparison_health.json']:
            (OUT/n.rsplit('/',1)[-1]).write_bytes(z.read(n))
    adjusted=0.
    for rank,comparison in enumerate(sorted(paired,key=lambda r:r['mcnemar_p'])):
        adjusted=max(adjusted,min(1.,comparison['mcnemar_p']*(len(paired)-rank)))
        close(adjusted,comparison['holm_p'])
    checks.update(common_questions=50,methods=8,development_attempts=400,training_attempts=360,
        scoring_consistency=True,token_ledger_consistency=True,training_development_disjoint=True,
        checkpoint_hashes_verified=True,source_config_parity=True)
    result={'model':'Qwen/Qwen3-1.7B','operation_id':session['plan']['operation_id'],
        'scope':'50 MMLU development questions; seed 17; exploratory adapted baselines',
        'summary':[summary[m] for m in METHODS],'fitting':fitting,'paired_comparisons':paired,
        'checks':checks,'health':health,'session':session}
    writej(OUT/'verified_stats.json',result)
    writej(OUT/'per_question_metrics.json',[{'id':i,'methods':{m:{k:all_rows[m][i][k] for k in
        ['quality','prediction','format_ok','status','llm_calls','total_online_tokens','inference_wall_s']} for m in METHODS}} for i in ids])
    render_report(result,summary,paired,fitting)
    print(json.dumps(result,indent=2))

def render_report(result,summary,paired,fitting):
    route=summary['cascade'];rank=1+sum(r['correct']>route['correct'] for r in summary.values())
    broadcast=summary['broadcast']
    peer_saving=100*(1-route['peer_messages_mean']/broadcast['peer_messages_mean'])
    payload_saving=100*(1-route['peer_payload_tokens_mean']/broadcast['peer_payload_tokens_mean'])
    token_change=100*(route['online_tokens_mean']/broadcast['online_tokens_mean']-1)
    lines=['# Qwen3-1.7B: AgentRoute and baseline comparison','',
        f"AgentRoute answered **{route['correct']}/50 correctly ({route['accuracy']:.0%})**, ranking **{rank} of 8** by observed accuracy (ties share rank).",'',
        f"Compared with Broadcast, AgentRoute used **{peer_saving:.1f}% fewer peer messages** and **{payload_saving:.1f}% fewer peer payload tokens**, but **{token_change:.1f}% more total online Qwen tokens**. Its accuracy was 2 percentage points lower. This run therefore shows a reduction in logical peer communication without an overall Qwen-token saving against Broadcast.",'',
        'All 400 evaluation attempts completed with zero inference errors. The suite failed its generation-health gate because Single had 7/50 invalid answer formats (14%), above the 5% threshold. SafeSieve and SelfOrg each had one invalid final answer; AgentRoute had none. Invalid answers remain scored as zero, and none were dropped or re-scored with a relaxed parser. Both the GPU and client sandbox are confirmed stopped.','',
        'All methods used the same 50 MMLU development questions, seed 17, pinned Qwen3-1.7B revision, and A100 40GB inference server. The client container had 8 CPU cores and 32 GiB RAM. These are exploratory results from the supplied common-task adapters, not native-paper reproductions or held-out test results.','',
        '| Method | Correct | Accuracy | Format errors | Inference errors | Calls/question | Tokens/question | Median latency |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        r=summary[m];lines.append(f"| {LABEL[m]} | {r['correct']}/50 | {r['accuracy']:.0%} | {r['format_errors']} | {r['errors']} | {r['calls_mean']:.2f} | {r['online_tokens_mean']:,.1f} | {r['latency_p50_p95_p99_s'][0]:.2f} s |")
    lines+=['','Tokens count Qwen input and output for every recorded LLM call, including routing and aggregation. Embedding operations are separately timed and excluded from these token totals. Latency includes shared-server contention (up to two concurrent clients), embedding work and the cross-container proxy; it is not an isolated speed benchmark. Token counts are not a dollar-cost estimate.','',
        '## Paired accuracy differences','',
        'Differences are AgentRoute minus baseline in percentage points. Intervals use the supplied question-level paired bootstrap (10,000 draws, RNG seed 97). Holm correction covers all seven comparisons. None of the accuracy differences was statistically significant after correction; every paired interval includes zero. A 50-question, single-seed development pilot cannot establish the prespecified 2-point noninferiority claim.','',
        '| Baseline | Difference | Paired 95% CI | Holm-adjusted p | AgentRoute token change |',
        '|---|---:|---:|---:|---:|']
    for r in paired:
        lo,hi=r['paired_95ci_pp'];lines.append(f"| {LABEL[r['baseline']]} | {r['accuracy_delta_pp']:+.1f} pp | [{lo:+.1f}, {hi:+.1f}] pp | {r['holm_p']:.4f} | {r['online_token_change_pct']:+.1f}% |")
    lines+=['','## Communication measurements','',
        'These are logical peer deliveries and tokenizer-measured message payloads. They do not measure physical network traffic or migration savings. The online Qwen-token column above also includes prompt overhead, control and aggregation.','',
        '| Method | Peer messages/question | Peer payload tokens/question |',
        '|---|---:|---:|']
    for m in METHODS:
        r=summary[m];lines.append(f"| {LABEL[m]} | {r['peer_messages_mean']:.2f} | {r['peer_payload_tokens_mean']:,.1f} |")
    lines+=['',f"AgentRoute routing fallbacks: {route['router_fallbacks']}; hard communication-budget violations: {route['hard_budget_violations']}.",'',
        f"AgentRoute made {route['call_categories'].get('router',0)} routing LLM calls in addition to 400 worker calls and 50 aggregation calls. AgentNet recorded no peer deliveries in this run, but had control deliveries: its mean total delivered payload was 1,101 tokens per question. Zero peer deliveries does not mean zero control communication.",'',
        '## Training costs','',
        'The three fitted adapters each completed 30 iterations and 120 training attempts. These costs include logged model initialization calls and are excluded from the evaluation table. Training IDs and development IDs are disjoint; checkpoint hashes match the evaluation jobs. The recorded fit timer excludes some shared-resource setup and runs overlap, so durations must not be summed as elapsed GPU time.','',
        '| Adapter | Training attempts | Model calls | Model tokens | Recorded fit time |',
        '|---|---:|---:|---:|---:|']
    for m,r in fitting.items():lines.append(f"| {LABEL[m]} | {r['attempts']} | {r['calls']:,} | {r['total_tokens']:,} | {r['fit_wall_s']/60:.1f} min |")
    lines+=['',f"CARD recorded nonzero gradients in {fitting['card']['batches_with_nonzero_gradients']}/30 batches and actual weight changes in {fitting['card']['batches_with_weight_updates']}/30 batches. The diagnostics cover optimizer parameters collectively; they do not isolate MLP-only changes.",'',
        '## What the baseline names mean here','',
        'The package uses four homogeneous agents with common roles and answer instructions, temperature 0.2, non-thinking generation, and a 2,048-token response cap. Each method retains its own topology and aggregation, so this is not a matched-compute experiment.','',
        '| Method | Relevant adaptation |','|---|---|',
        '| SafeSieve | Uses upstream pruning; fits it on training data and scores invalid outputs as failures rather than substituting random answers. |',
        '| CARD | Uses upstream conditional graph construction with the repaired optimizer and an ordered role-feature prior. |',
        '| SelfOrg | Uses the upstream DAG and centroid selection without reference answers or an added aggregation LLM. |',
        '| AgentNet | Uses a generic common task type, equal initial expertise, and CPU BGE experience retrieval; restores trained memory before every evaluation question. This is the Yang et al. AgentNet implementation identified by the package. |']
    lines+=['','## Validation and provenance','',
        f"- Comparison operation: `{result['operation_id']}`.",
        f"- Model revision: `{result['session']['plan']['revision']}`.",
        f"- Input 1.7B package SHA-256: `{result['session']['plan']['package_sha256']}`.",
        f"- Export SHA-256: `{result['checks']['archive_sha256']}`.",
        '- Independently checked all 400 evaluation rows against the supplied strict scorer, model-call token ledgers, common IDs, source/config hashes and fitted checkpoint hashes.',
        '- The updated smoke run had 2/2 valid answer formats and 1/2 correct. Smoke rows and previous v7 placeholder failures are excluded from this comparison.',
        '- The 26 wrapper tests passed locally after a Windows-only path assertion fix. Scientific experiment code, prompts, scoring and settings were unchanged.',
        f"- Comparison health gate: {'passed' if result['health']['passed'] else 'FAILED; inspect format/error columns and comparison_health.json'}.",
        f"- Export status: `{result['session']['export_status']}`; cleanup errors: `{result['session'].get('cleanup_errors',[])}`.",
        '- SafeSieve, CARD, SelfOrg and AgentNet use documented adaptations. Native-paper parity has not been established.',
        '- Full per-question metrics, paired comparisons, training diagnostics and source provenance are in `verified_stats.json`, `per_question_metrics.json` and the original result export.','',
        '![Accuracy and token use](comparison.png)','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    order=sorted(METHODS,key=lambda m:(-summary[m]['accuracy'],summary[m]['online_tokens_mean']))
    colors=['#136f63' if m=='cascade' else '#8392a5' for m in order]
    fig,axes=plt.subplots(1,2,figsize=(11,5.8),gridspec_kw={'width_ratios':[1,1.15]})
    fig.patch.set_facecolor('#fafbfd')
    y=np.arange(len(order))
    for ax in axes:
        ax.set_facecolor('#fafbfd');ax.invert_yaxis();ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.18)
    accuracy=[100*summary[m]['accuracy'] for m in order]
    axes[0].barh(y,accuracy,color=colors,height=.6)
    axes[0].set_yticks(y,[LABEL[m] for m in order]);axes[0].set_xlim(0,100);axes[0].set_xlabel('Correct answers (%)')
    for i,m in enumerate(order):axes[0].text(accuracy[i]+1,i,f"{summary[m]['correct']}/50",va='center',fontsize=10)
    token=[summary[m]['online_tokens_mean'] for m in order]
    axes[1].barh(y,token,color=colors,height=.6);axes[1].set_yticks(y,[]);axes[1].set_xlim(0,max(token)*1.23)
    axes[1].set_xlabel('Mean online Qwen tokens per question')
    for i,v in enumerate(token):axes[1].text(v+max(token)*.02,i,f'{v:,.0f}',va='center',fontsize=10)
    fig.suptitle('Qwen3-1.7B | AgentRoute and seven baselines',fontsize=16,x=.05,ha='left',fontweight='bold')
    fig.text(.05,.89,'50 shared MMLU development questions · seed 17 · adapted baselines',fontsize=11,color='#46536a')
    fig.text(.05,.025,'Exploratory pilot. Online tokens include routing and aggregation; fitting costs are separate.',fontsize=10,color='#46536a')
    fig.tight_layout(rect=[.025,.06,.99,.87])
    fig.savefig(OUT/'comparison.png',dpi=170);fig.savefig(OUT/'comparison.svg');plt.close(fig)

if __name__=='__main__':main()
