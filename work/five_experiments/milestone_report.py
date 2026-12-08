"""Summarize the frozen Experiment 3 panel with question-clustered uncertainty."""
import json,random
from pathlib import Path

root=Path(__file__).resolve().parents[2]
folder=root/'outputs/agentroute_five_experiments/experiment3_verified'
stats=json.loads((folder/'quality-summary.json').read_text())
rows={}
for p in folder.glob('shard*/[0-9]*.json'):
    r=json.loads(p.read_text());rows[r['question'],r['seed'],r['method']]=r
assert len(rows)==1008
def tokens(r):return sum(x['input_tokens']+x['output_tokens'] for x in r['initial']+r['revised'])
def cluster(m):
    seeds=(17,29,43);n=48
    ar=[sum(tokens(rows[q,s,'cascade']) for s in seeds) for q in range(n)]
    control=[sum(tokens(rows[q,s,m]) for s in seeds) for q in range(n)]
    quality=[sum(rows[q,s,m]['correct'] for s in seeds)/3 for q in range(n)]
    rng=random.Random(7381);effects=[];accuracies=[]
    for _ in range(10000):
        sample=rng.choices(range(n),k=n)
        effects.append(1-sum(ar[j] for j in sample)/sum(control[j] for j in sample))
        accuracies.append(sum(quality[j] for j in sample)/n)
    effects.sort();accuracies.sort()
    return {'accuracy_95':[accuracies[249],accuracies[9749]],'token_saving':1-sum(ar)/sum(control),'token_saving_95':[effects[249],effects[9749]]}
def pct(x):return f'{x*100:.1f}%'
lines=['# Experiment 3 | Qwen3-1.7B','', 'The private-information panel contains 48 synthetic table lookup questions, three seeds, seven policies and 1,008 completed evaluations. Each question requires an index and a lookup table held by different workers. Four workers each make an initial and a revision inference. A local vote chooses the final answer. All comparisons use the same question identities.','', '| Policy | Correct / 144 | Accuracy (95% interval) | Mean input + output tokens | AgentRoute token saving (95% interval) |', '|---|---:|---:|---:|---:|']
for m,r in stats.items():
    ext=cluster(m);r.update(ext);bounds=ext['accuracy_95'];saving=ext['token_saving_95']
    lines.append(f"| {m} | {r['correct']} | {pct(r['correct']/144)} ({pct(bounds[0])} to {pct(bounds[1])}) | {r['mean_tokens']:.1f} | {pct(ext['token_saving'])} ({pct(saving[0])} to {pct(saving[1])}) |")
lines+=['','Negative token savings mean AgentRoute consumed more tokens. Intervals resample questions with all three seeds together. The accuracy contrasts use paired question-level differences with Holm correction across six comparisons.','', '| Comparison with AgentRoute | Accuracy difference (percentage points) | Paired 95% interval | Holm p |','|---|---:|---:|---:|']
for m,r in stats.items():
    if m=='cascade':continue
    lo,hi=r['paired_question_bootstrap_95']
    lines.append(f"| {m} | {100*r['agentroute_accuracy_difference']:.1f} | {100*lo:.1f} to {100*hi:.1f} | {r['holm_p']:.4f} |")
ar=stats['cascade']
lines+=['',f"AgentRoute lost a correct initial candidate in {ar['initial_correct_candidate_lost']} of {ar['had_initial_correct_candidate']} eligible runs. Selecting the first worker's final answer instead gave {ar['first_worker_correct']}/144 correct. Both necessary clue owners had a path to {ar['recipients_with_paths_from_both_clue_owners']}/{ar['recipients']} recipient revision prompts. A path measures availability of a report from its owner. Whether its generated text conveys the clue requires content auditing.",'','The synthetic task, four workers, 128-token generation cap and fixed two rounds define this result. The earlier shared-question study used other decoding and stopping settings. Its MMLU and BBH findings are reported separately in the [published report](https://github.com/smfatima3/AgentRoute/blob/c0ebcb487f44f3ddd1e266e07685df932e86f853/results/quality/QUALITY_REPORT.md).']
(folder/'EXPERIMENT_3_REPORT.md').write_text('\n'.join(lines)+'\n');(folder/'paired_details.json').write_text(json.dumps(stats,indent=2))

import re
from collections import Counter
def normalize(s):return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))
content={}
for m in stats:
    complete=0
    total=0
    for (q,seed,method),r in rows.items():
        if method!=m:continue
        clues=[a['prompt'].split('Your record: ',1)[1] for a in r['initial'] if 'Your record: The' in a['prompt']]
        assert len(clues)==2
        for revision in r['revised']:
            text=normalize(revision['prompt']);total+=1
            complete+=all(normalize(clue) in text for clue in clues)
    content[m]={'recipient_prompts_with_both_clues_verbatim_normalized':complete,'revision_prompts':total}
(folder/'clue_content_audit.json').write_text(json.dumps(content,indent=2))
with (folder/'EXPERIMENT_3_REPORT.md').open('a') as f:
    f.write('\nAn exact-text audit found both private clues in '+str(content['cascade']['recipient_prompts_with_both_clues_verbatim_normalized'])+' of 576 AgentRoute revision prompts and '+str(content['dense']['recipient_prompts_with_both_clues_verbatim_normalized'])+' of 576 dense prompts. The check ignores case, whitespace and punctuation. Equivalent paraphrases can also carry the information.\n')
