"""Validate the paper's inputs, matched denominators, statistics and repeatability."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,itertools,json,math,random,re,sys
from pathlib import Path
from statistics import mean
from scipy.stats import binomtest,beta
R=Path(__file__).resolve().parents[1]; E=R/"evidence"
sys.path.insert(0,str(R/"implementation"))
from agentroute.evaluation import score_text
from quality_statistics import analyze as reference_private
def read(n):return json.loads((E/n).read_bytes())
def close(a,b):
    if a is None or b is None:assert a==b
    else:assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-10),(a,b)
def matching(data):
    table={}
    for c in data["systems"]["cells"]:
        p=c["panel"],c["model"],*c["condition"]
        unit=p,c["method"],c["rep"]
        assert unit not in table
        table[unit]=c
    out=defaultdict(list)
    for (key,m,rep),c in table.items():
        ref=table.get((key,"cascade",rep))
        if m=="cascade" or not ref:continue
        if any(c[k]!=ref[k] for k in ("cohort","shard","receiver")):continue
        for k,x in c["metrics"].items():
            a=ref["metrics"][k]
            if a is not None and x is not None:out[key,m,k].append((rep,a-x))
    assert len(out)==len(data["systems"]["paired"])
    for p in data["systems"]["paired"]:
        rs=sorted(out[tuple(p["condition"]),p["other"],p["metric"]])
        assert [r for r,_ in rs]==p["repetitions"]
        for (_,v),d in zip(rs,p["differences"]):close(v,d)
        close(mean(v for _,v in rs),p["mean_difference"])
        if len(rs)==3:
            ds=[v for _,v in rs]
            pv=sum(abs(sum(a*b for a,b in zip(ds,z)))>=abs(sum(ds))-1e-10 for z in itertools.product((-1,1),repeat=3))/8
            close(pv,p["exploratory_exact_sign_flip_p"])
def heldout(data,tables,obs):
    for label in ["frozen","available"]:
        qs=set(data["heldout"]["selected_questions"]) if label=="frozen" else {r["task"]["question_id"] for r in obs}
        grouped=defaultdict(dict)
        for x in obs:
            t=x["task"]
            if t["group"] in ("main_mmlu","short_bbh") and t["question_id"] in qs:
                a=grouped[t["dataset"],x["model"],t["method"]]
                assert t["question_id"] not in a
                a[t["question_id"]]=x
        families=defaultdict(list)
        for r in tables[label]:
            d,m,k=r["dataset"],r["model"],r["other"]
            a,b=grouped[d,m,"cascade"],grouped[d,m,k]
            common=sorted(a.keys() & b.keys())
            dif=[a[q]["quality"]-b[q]["quality"] for q in common]
            assert r["n"]==len(dif) and r["correct"]==[int(sum(x[q]["quality"] for q in common)) for x in (a,b)]
            close(mean(dif),r["difference"])
            w,l=dif.count(1),dif.count(-1);n=len(dif)
            def bound(v):
                return (beta.ppf(.0125,v,n-v+1) if v else 0,beta.ppf(.9875,v+1,n-v) if v<n else 1)
            wi,lo=bound(w),bound(l)
            close(r["accuracy_ci"][0],wi[0]-lo[1]);close(r["accuracy_ci"][1],wi[1]-lo[0])
            pv=binomtest(w,w+l).pvalue if w+l else 1
            families[d,m].append((pv,k,r["holm"]))
            toks=[(a[q]["tokens"],b[q]["tokens"]) for q in common if a[q]["usage_complete"] and b[q]["usage_complete"]]
            assert len(toks)==r["metered"]
            def ratio(x):return 1-sum(i for i,_ in x)/sum(j for _,j in x)
            close(ratio(toks),r["saving"])
            rng=random.Random(817);boots=sorted(ratio(rng.choices(toks,k=len(toks))) for _ in range(5000))
            for pos,endpoint in zip((124,4874),r["saving_ci"]):close(boots[pos],endpoint)
        for rows in families.values():
            prev=0
            for i,(pv,_,expected) in enumerate(sorted(rows)):
                prev=max(prev,min(1,(7-i)*pv));close(prev,expected)
def main():
    d=read("statistics.json");t=read("paper_tables.json");m=read("mechanism.json")
    cells={(c["model"],c["panel"],c["key"]):c for c in d["systems"]["cells"]}
    counts=Counter();held=[];ids=set();captures=set();obs={}
    with gzip.open(E/"observations.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            x=json.loads(line);k=x["model"],x["panel"],x["key"];assert k not in ids;ids.add(k);counts[k[1]]+=1
            if k[1]=="heldout":
                close(score_text(x["final_text"],x["reference"])["quality"],x["quality"]);held.append(x);continue
            if k[1]=="e5":
                a=d["private_clue_and_repeats"][k[0]]
                ref=next(r for r in a["repeats"] if r["key"]==k[2])
                assert (x["reference_sha256"],x["original_sha256"],x["match"])==(ref["reference"],ref["repeat"],ref["match"])
                continue
            c=cells[k];metrics=c["metrics"]
            if k[1]=="transport":
                z=x["metrics"];n=z["scheduled"];pc=sum(int(b)*v for b,v in x["ip_length_counts"].items())
                assert x["capture"] not in captures;captures.add(x["capture"])
                close(pc,metrics["receiver_ip_bytes"]);close(pc/n,metrics["receiver_ip_bytes_per_offered_query"])
                close(sum(v<=5 for v in z["latencies_s"])/z["steady_s"],metrics["delivery_goodput_queries_per_s"])
                close(1-z["counts"]["completed"]/n,metrics["failure_fraction"])
                lat=sorted(z["latencies_s"]);close(lat[math.ceil(.95*len(lat))-1] if lat else None,metrics["p95_recorded_latency_s"])
            else:
                es=x["events"];finished=[e for e in es if "finish" in e];lat=sorted(e["finish"]-e["scheduled"] for e in finished)
                zz=dict(offered=len(es),completed=len(finished),correct_per_offered=sum(e["correct"] for e in finished)/len(es),
                    dropped=sum(bool(e.get("dropped")) for e in es),errors=sum(e["error"] for e in es),
                    correct_within_10s_per_second=sum(e["correct"] and e["finish"]-e["scheduled"]<=10 for e in finished)/64,
                    delivered_body_bytes=sum(e["body"] for e in finished),completed_call_tokens=sum(e["tokens"] for e in finished),
                    p95_completed_s=lat[math.ceil(.95*len(lat))-1] if lat else None)
                for col,val in zz.items():close(val,metrics[col])
    matching(d);heldout(d,t,held)
    # Rerun the frozen question-level private policy statistics, including 10k sign flips/Holm.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        with gzip.open(E/"private-trials.jsonl.gz","rt",encoding="utf8") as src:
            for l in src:
                model,cohort,key,sha,raw=json.loads(l);fold=temp/model/"shard0";fold.mkdir(exist_ok=True,parents=True)
                (fold/(key+".json")).write_text(raw,encoding="utf8")
        for model,s in t["private"].items():
            stats=reference_private(temp/model)
            for method,a in s.items():
                for key,value in a.items():
                    v=stats[method][key]
                    if isinstance(value,list):
                        for i,j in zip(v,value):close(i,j)
                    else:close(v,value)
    counts["e3"]=sum(a["independently_scored_e3"] for a in d["private_clue_and_repeats"].values())
    assert counts==Counter({k:sum(v.values()) for k,v in d["coverage"].items()}) and sum(counts.values())==4003
    h=d["historical_heldout"]["study"];historic=list(csv.DictReader((E/"historical/heldout/statistics/QUESTION_RESULTS.csv").open(encoding="utf8",newline="")))
    assert len(historic)==h["held_out_records"]
    for ds,p in h["primary"].items():
        for me,stats in p["summaries"].items():
            rows=[x for x in historic if x["method"]==me and x["group"]==("main_mmlu" if ds=="mmlu" else "short_bbh")]
            assert (len(rows),sum(float(x["quality"]) for x in rows),sum(int(x["total_online_tokens"]) for x in rows))==(stats["n"],stats["correct"],stats["total_tokens"])
    assert m["by_model"]["14B"]["cascade"]["totals"]["strict_minority"]==16
    from agentroute.evidence_policy import choose_answer
    repeat_keys=set()
    with gzip.open(E/"repeat-pairs.jsonl.gz","rt",encoding="utf8") as inp:
        for line in inp:
            x=json.loads(line); answers=[]
            for field,hsh in zip(("reference","repeat"),x["hashes"]):
                text=x[field];assert hashlib.sha256(text.encode()).hexdigest()==hsh
                rec=json.loads(text);_,vote=choose_answer(rec["initial"],rec["revised"],"mcq")
                assert vote["selected_answer"]==rec["vote"]["selected_answer"]
                answers.append(vote["selected_answer"])
            assert answers[0]==answers[1]
            repeat_keys.add((x["model"],x["key"]))
    assert len(repeat_keys)==24
    result=dict(check="passed",counts=dict(counts),matched_system_metric_contrasts=len(d["systems"]["paired"]),
                packet_histograms=len(captures),scored_heldout=len(held),paired_quality_contrasts=len(t["frozen"])+len(t["available"]),
                verified_private_trials=m["verified_trials"],verified_routes=m["verified_recipient_routes"])
    (R/"audit/verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result))
if __name__=="__main__": main()

