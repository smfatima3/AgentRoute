"""Machine-readable manuscript claim register. Run after verify.py."""
from pathlib import Path
import json
from statistics import mean
R=Path(__file__).resolve().parents[1];E=R/"evidence"
read=lambda p:json.loads((E/p).read_bytes())
s=read("statistics.json"); t=read("paper_tables.json"); m=read("mechanism.json")
claims=[]
def check(section,claim,source,actual,expected):
    assert actual==expected,(claim,actual,expected)
    claims.append(dict(section=section,claim=claim,evidence=source,observed=actual))
def pct(x):return round(100*x,1)
def phys(n,link):return next(r for r in t["physical"] if (r["agents"],r["link"])==(n,link))
def h(panel,model,ds):return next(r for r in t[panel] if (r["model"],r["dataset"],r["other"])==(model,ds,"dense"))
def scale(v):return [pct(x) for x in v]
def main():
    check("Methods","Study census","statistics.coverage",[sum(s["coverage"][k].values()) for k in ["live","e4","transport","e3","e5","heldout"]],[540,180,84,2016,24,1159])
    check("Methods","Unique primary measurements","statistics.saved_primary",s["saved_primary"],4003)
    check("Figure 3","High-load condition support","paper_tables.physical",[r["failure_fraction"]["n"] for r in t["physical"]],[2,1,1,1,1,1])
    check("Abstract, 5.1","Traffic sign","paper_tables.physical",sum(r["receiver_ip_bytes_per_offered_query"]["delta"]<0 for r in t["physical"]),6)
    for n,values in [(4,[28.27,30.10,6.5,-5.7]),(8,[5.33,7.07,32.6,-8.0])]:
        r=phys(n,"constrained");g=r["delivery_goodput_queries_per_s"]
        check("5.1",str(n)+" agents, timely throughput and failure change","paper_tables.physical",[round(g["dense"],2),round(g["agentroute"],2),pct(g["delta"]/g["dense"]),pct(r["failure_fraction"]["delta"])],values)
    r=phys(16,"constrained");b=r["receiver_ip_bytes_per_offered_query"];g=r["delivery_goodput_queries_per_s"]
    check("5.1","16-agent constrained limit","paper_tables.physical",[round(b["dense"]/1000,1),round(b["agentroute"]/1000,1),pct(1-b["agentroute"]/b["dense"]),g["dense"],g["agentroute"],pct(r["failure_fraction"]["delta"])],[157.8,122.7,22.3,0,0,-1.7])
    for model,expected in [("8B",[16,14,25,16]),("14B",[16,15,8,11])]:
        live=t["live"][model];stress=live["stress"]
        check("5.1",model+" live directions and completed requests","paper_tables.live",[live["delivered_body_bytes"]["lower"],live["p95_completed_s"]["lower"],stress["completed"]["agentroute"],stress["completed"]["dense"]],expected)
        check("5.1",model+" live offered and timely correct","paper_tables.live.stress",[stress["offered"]["agentroute"],stress["offered"]["dense"],stress["correct_within_10s_per_second"]["agentroute"],stress["correct_within_10s_per_second"]["dense"]],[128,128,0,0])
    for model,pairs in [("8B",[87,85,10.2,6.2,14.3]),("14B",[85,86,2.7,-7.3,10.2])]:
        r=h("available",model,"mmlu");check("5.2",model+" overlapping 100 MMLU questions","paper_tables.available",r["correct"]+[pct(r["saving"])]+scale(r["saving_ci"]),pairs)
    check("Table 1","Frozen paired counts and adjusted accuracy p","paper_tables.frozen",[(h("frozen",model,ds)["n"],h("frozen",model,ds)["holm"]) for model in ["8B","14B"] for ds in ["mmlu","bbh"]],[(28,1),(12,1),(28,1),(12,1)])
    for model,expected in [("1.7B",[47,41,4.2,-2.8,11.8,1]),("8B",[57,67,-6.9,-16.,1.4,.4737]),("14B",[62,141,-54.9,-68.8,-41.,.0006])]:
        a=t["private"][model];d=a["dense"]
        check("5.3",model+" private paired quality","paper_tables.private",[a["cascade"]["correct"],d["correct"],pct(d["agentroute_accuracy_difference"])]+scale(d["paired_question_bootstrap_95"])+[round(d["holm_p"],4)],expected)
    v=m["by_model"]["14B"]["cascade"];a=v["association"]
    check("5.3","Revision accuracy by clue access","mechanism.by_model",a["counts"],[155,162,123,414])
    check("5.3","Clustered association and within-question sensitivity","mechanism.by_model",[pct(a["difference"]),*scale(a["ci"]),a["within_questions"],pct(a["within_difference"]),*scale(a["within_ci"])],[66.,50.,80.1,26,53.7,33.4,73.8])
    check("5.3","First removal of missing owner edges","mechanism.omitted_owner_edges",m["omitted_owner_edges"]["14B"],{"same_answer":436,"representative_group":75})
    check("5.3","Eligible and lost by local vote, strict minorities","mechanism.by_model", [v["totals"]["eligible"],v["totals"]["lost"],v["totals"]["strict_minority"],m["by_model"]["14B"]["dense"]["totals"]["eligible"],m["by_model"]["14B"]["dense"]["totals"]["lost"]],[69,16,16,69,0])
    for model,expected in [("8B",[74,.0102]),("14B",[74,.2829])]:
        r=t["private"][model]["no_dissent_filter"];check("5.4",model+" same-answer filter ablation","paper_tables.private",[r["correct"],round(r["holm_p"],4)],expected)
    q=t["private"]["14B"]
    check("5.4","14B component controls","paper_tables.private",[q[k]["correct"] for k in ("no_grouping","random_matched","no_comm","centralized")],[78,45,36,48])
    for model,target in [("8B",-10.4),("14B",2.1)]:
        b=t["faults"][model]["burst"];check("5.4",model+" burst correct/offered pp","paper_tables.faults",[b["n"],pct(b["delta"])],[3,target])
    history=s["historical_heldout"]["study"]["primary"]
    for ds,want in [("mmlu",[63,63,100,8.4]),("bbh",[11,12,50,12.8])]:
        a=history[ds];r=a["paired"]["dense"];check("5.2","historical "+ds,"historical_heldout.study.primary",[a["summaries"]["cascade"]["correct"],a["summaries"]["dense"]["correct"],r["n"],pct(r["token_saving"])],want)
    check("5.2","Historical AgentNet MMLU","historical_heldout.study.primary.mmlu",[history["mmlu"]["summaries"]["agentnet"]["correct"],round(history["mmlu"]["paired"]["agentnet"]["holm_p"],4)],[76,.0164])
    check("5.4","Reproducibility matches","current repeat joins and historical independent receipt",[s["private_clue_and_repeats"][x]["repeat_answer_matches"] for x in ("8B","14B")]+[t["historical_repeat_matches"]],[12,12,12])
    (R/"audit/claims.json").write_text(json.dumps(claims,indent=2),encoding="utf8")
    print(len(claims),"claim groups verified")
if __name__=="__main__":main()

