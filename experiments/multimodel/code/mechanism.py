"""Recompute the private-clue routes, votes and question-clustered associations offline."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"implementation"))
from agentroute.answer_keys import answer_key
from agentroute.evidence_policy import choose_answer,select_reports
from independent_parser import final

def selected(row,i):
    m=row["method"]; reports=row["initial"]; candidates=[x for x in reports if x["sender"]!=i]
    if m=="dense" or (m=="centralized" and i==0):return candidates
    if m=="centralized":return [reports[0]]
    if m=="no_comm":return []
    ans=select_reports(reports[i]["text"],candidates,"mcq",m!="no_dissent_filter",m!="no_grouping")[:3]
    if m=="random_matched":
        return random.Random(f"{row['question']}/4/{row['seed']}/{i}").sample(candidates,len(ans))
    return ans

def cluster_contrast(counts):
    # Columns: correct full-path, all full-path, correct partial-path, all partial-path.
    a=np.array([counts[q] for q in range(48)],dtype=float)
    totals=a.sum(axis=0)
    if min(totals[1],totals[3])==0:return None
    def delta(x):return x[...,0]/x[...,1]-x[...,2]/x[...,3]
    rng=np.random.default_rng(817)
    draws=a[rng.integers(0,48,(10000,48))].sum(axis=1)
    valid=(draws[:,1]>0)&(draws[:,3]>0)
    eligible=a[(a[:,1]>0)&(a[:,3]>0)]
    within=delta(eligible)
    reps=within[rng.integers(0,len(within),(10000,len(within)))].mean(axis=1) if len(within) else []
    return dict(counts=totals.astype(int).tolist(),difference=float(delta(totals)),
                ci=np.quantile(delta(draws[valid]),[.025,.975]).tolist(),valid_bootstraps=int(valid.sum()),
                within_questions=len(eligible),within_difference=float(within.mean()) if len(within) else None,
                within_ci=np.quantile(reps,[.025,.975]).tolist() if len(reps) else [])

def run():
    grouped=defaultdict(Counter); questions=defaultdict(lambda:defaultdict(lambda:[0,0,0,0]))
    missed=defaultdict(Counter);graphs={};seen=set()
    with gzip.open(ROOT/"evidence/private-trials.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            model,cohort,key,sha,raw=json.loads(line)
            assert hashlib.sha256(raw.encode()).hexdigest()==sha
            row=json.loads(raw);method=row["method"];q=row["question"]
            assert (model,key) not in seen
            seen.add((model,key)); own=row["initial"]; revised=row["revised"]
            _,vote=choose_answer(own,revised,"mcq")
            gold=row["gold"]; selected_answer=vote["selected_answer"]
            assert selected_answer==row["vote"]["selected_answer"] and (gold==selected_answer)==row["correct"]
            owners={i for i,r in enumerate(own) if "Your record: The" in r["prompt"]}
            assert len(owners)==2
            prompts="\n".join(w["prompt"] for w in own)
            idx=re.search(r"The lookup index is (\d)\.",prompts)[1]
            mapping=re.search(r"The table maps ([^.]+)\.",prompts)[1]
            assert dict(pair.split(" to ") for pair in mapping.split(", "))[idx]==gold
            stat=grouped[model,method]
            stat["trials"]+=1;stat["correct"]+=row["correct"]
            hit=gold in vote["initial_answers"]
            stat["eligible"]+=hit;stat["lost"]+=hit and not row["correct"]
            if hit and not row["correct"]:
                votes=vote["vote_counts"]
                reason=("no_effective_gold" if gold not in votes else
                        "strict_minority" if votes[gold]<max(votes.values()) else "lost_on_tie")
                stat[reason]+=1
            edges=[]
            for route in row["routes"]:
                i=route["to"];chosen=[x["sender"] for x in selected(row,i)]
                assert route["senders"]==chosen
                full=owners.issubset({i,*chosen});valid=final(revised[i]["text"])==gold
                stat["recipients"]+=1;stat["full"]+=full;stat["edges"]+=len(chosen)
                off=0 if full else 2
                questions[model,method][q][off]+=int(valid);questions[model,method][q][off+1]+=1
                edges.extend((j,i) for j in chosen)
                if method=="cascade":
                    peers=[r for r in own if r["sender"]!=i]
                    pre=[x["sender"] for x in select_reports(own[i]["text"],peers,"mcq")]
                    for j in owners-{i,*chosen}:
                        same=answer_key(own[i]["text"],"mcq")==answer_key(own[j]["text"],"mcq") and answer_key(own[j]["text"],"mcq") is not None
                        why="same_answer" if same else ("representative_group" if j not in pre else "cap")
                        missed[model][why]+=1
            if q==0 and row["seed"]==17 and model=="14B" and method in ("cascade","dense"):
                graphs[method]=dict(owners=sorted(owners),edges=edges,question=q,seed=17,correct=row["correct"])
    assert len(seen)==3024
    ref=json.loads((ROOT/"evidence/paper_tables.json").read_bytes())["private"]
    out={}
    for (model,m),s in grouped.items():
        other=ref[model][m]
        assert (s["trials"],s["correct"],s["eligible"],s["lost"],s["full"])==(other["n_runs"],other["correct"],other["had_initial_correct_candidate"],other["initial_correct_candidate_lost"],other["recipients_with_paths_from_both_clue_owners"])
        out.setdefault(model,{})[m]=dict(totals=dict(s),association=cluster_contrast(questions[model,m]))
    result=dict(by_model=out,omitted_owner_edges={k:dict(v) for k,v in missed.items()},examples=graphs,
                verified_trials=len(seen),verified_recipient_routes=sum(x["recipients"] for x in grouped.values()))
    (ROOT/"evidence/mechanism.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for m in ("1.7B","8B","14B"):print(m,out[m]["cascade"]["association"],dict(missed[m]))
if __name__=="__main__":run()
