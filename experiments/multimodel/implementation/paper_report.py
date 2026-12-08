"""Render the paper tables, claim boundaries and figure after paper_analysis.py."""
import json
from statistics import mean

from scipy.stats import beta
from paper_analysis import LOCAL, OUT, read, token_intervals
from campaign_statistics import heldout_statistics

MODELS = ("8B", "14B")
DATASETS = ("mmlu", "bbh")
NAMES = {"cascade":"AgentRoute", "dense":"Dense", "no_comm":"No communication",
         "single":"Single agent", "safesieve":"SafeSieve", "card":"CARD", "selforg":"SelfOrg",
         "agentnet":"AgentNet", "random_matched":"Random matched", "no_dissent_filter":"Without dissent filter",
         "no_grouping":"Without grouping", "centralized":"Centralized"}


def conservative(wins, losses, n):
    # Two simultaneous intervals for discordance probabilities, with Bonferroni coverage.
    def bounds(k):
        return (float(beta.ppf(.0125,k,n-k+1)) if k else 0.,
                float(beta.ppf(.9875,k+1,n-k)) if k<n else 1.)
    w, l = bounds(wins), bounds(losses)
    return [w[0]-l[1],w[1]-l[0]]


def contrasts(panel):
    selected = set(panel["selected_questions"])
    rows = {(r["model"],r["dataset"],r["method"],r["question"]):r for r in panel["all_heldout_rows"]
            if r["group"] in ("main_mmlu","short_bbh") and r["question"] in selected}
    result=[]
    for r in panel["paired"]:
        model,ds,method = r["model"],r["dataset"],r["other"]
        n=r["accuracy"]["n"]
        if not n:
            continue
        both=[(a["quality"],b["quality"]) for q in sorted(selected)
              if (a:=rows.get((model,ds,"cascade",q))) and (b:=rows.get((model,ds,method,q)))
              and a["quality"] is not None and b["quality"] is not None]
        if len(both)!=n:
            raise ValueError("Common score count mismatch")
        result.append(dict(model=model,dataset=ds,other=method,n=n,
                           correct=[int(sum(v)) for v in zip(*both)],
                           difference=r["accuracy"]["mean_difference"],
                           accuracy_ci=conservative(r["wins"],r["losses"],n),
                           holm=r["holm_accuracy_p"],metered=r["tokens"]["n"],
                           saving=r["relative_token_reduction"],saving_ci=r["token_reduction_question_bootstrap_95"]))
    return result


def matched_systems(data, condition, metric):
    idx=next(r for r in data["systems"]["paired"] if r["condition"]==condition and
             r["other"]=="dense" and r["metric"]==metric)
    arms={m:[] for m in ("cascade","dense")}
    for c in data["systems"]["cells"]:
        if ([c["panel"],c["model"],*c["condition"]]==condition and
                c["rep"] in idx["repetitions"] and c["method"] in arms):
            arms[c["method"]].append(c["metrics"][metric])
    a,b=(mean(v) for v in arms.values())
    if abs((a-b)-idx["mean_difference"])>1e-6:
        raise ValueError("Matched systems difference disagrees")
    return dict(n=len(idx["repetitions"]),agentroute=a,dense=b,delta=a-b)


def make_summary(d):
    held=d["heldout"]
    rows=held["all_heldout_rows"]
    broader=heldout_statistics(rows,{r["question"] for r in rows if r["group"] in ("main_mmlu","short_bbh")})
    token_intervals(broader)
    private={m:a["e3_statistics"] for m,a in d["private_clue_and_repeats"].items()}
    old_dir=LOCAL.parent/"agentroute_five_experiments"
    private["1.7B"]=read(old_dir/"experiment3_verified"/"quality-summary.json")
    oldlive=read(old_dir/"E12_LIVE_PAIRED.json")
    repeats_old=read(old_dir/"E5_PRIVATE_VERIFICATION.json")
    physical=[]
    for n in (4,8,16):
        for link in ("ordinary","constrained"):
            c=["transport","shared","transport_scaling",n,link,"high"]
            physical.append(dict(agents=n,link=link,**{m:matched_systems(d,c,m) for m in (
                "delivery_goodput_queries_per_s","failure_fraction","receiver_ip_bytes_per_offered_query",
                "p95_recorded_latency_s")}))
    live={}
    for m in MODELS:
        live[m]={}
        for metric in ("delivered_body_bytes","p95_completed_s","correct_per_offered","correct_within_10s_per_second"):
            vals=[r["mean_difference"] for r in d["systems"]["paired"] if r["condition"][:2]==["live",m]
                  and r["other"]=="dense" and r["metric"]==metric]
            live[m][metric]=dict(lower=sum(x<0 for x in vals),same=vals.count(0),higher=sum(x>0 for x in vals))
        live[m]["stress"]={metric:matched_systems(d,["live",m,"constrained",16,2,"normal"],metric)
                           for metric in ("offered","completed","p95_completed_s","correct_within_10s_per_second")}
    historical_live_bytes=[r["contrasts"]["relay_http_payload_bytes_both_directions"]["mean_difference"]
                           for r in oldlive["comparisons"] if r["other"]=="dense"]
    faults={}
    for m in ("1.7B",*MODELS):
        faults[m]={k:matched_systems(d,["e4",m,"constrained",4,.5,k],"correct_per_offered")
                   for k in ("normal","burst","slow","unavailable_once","middleware")}
    return dict(frozen=contrasts(held),available=contrasts(broader),broader_arms=broader["arms"],
                private=private,physical=physical,live=live,faults=faults,
                historical_live_bytes_lower=sum(x<0 for x in historical_live_bytes),
                historical_live_dense_conditions=len(historical_live_bytes),
                historical_repeat_matches=sum(r["match_answer"] for r in repeats_old["results"]),
                historical_repeat_total=len(repeats_old["results"]))


def interval(value,ci):
    return f"{100*value:.1f} [{100*ci[0]:.1f}, {100*ci[1]:.1f}]"


def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in (headers,["---"]*len(headers),*rows))


def quality_table(rows):
    return table(["Model","Panel","Scored pairs","Correct, AR / dense","Accuracy Δ, pp [95% CI]",
                  "Holm p","Online tokens saved, % [95% CI]"],[
        (m,ds.upper(),r["n"]," / ".join(map(str,r["correct"])),interval(r["difference"],r["accuracy_ci"]),
         f"{r['holm']:.3f}",interval(r["saving"],r["saving_ci"]))
        for m in MODELS for ds in DATASETS for r in rows if (r["model"],r["dataset"],r["other"])==(m,ds,"dense")])


def draw_figure(summary,historical):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(left,right)=plt.subplots(1,2,figsize=(10.6,4),layout="constrained")
    vals=[]
    for model in ("1.7B",*MODELS):
        for ds in DATASETS:
            if model=="1.7B":
                r=historical["primary"][ds]["paired"]["dense"]
                vals.append((f"{model} {ds.upper()}*",r["token_saving"],r["token_saving_paired_stratified_ci95"]))
            else:
                r=next(x for x in summary["frozen"] if (x["model"],x["dataset"],x["other"])==(model,ds,"dense"))
                vals.append((f"{model} {ds.upper()}",r["saving"],r["saving_ci"]))
    def panel(axis,values,title,label,color):
        for i,(_,v,(lo,hi)) in enumerate(values):
            axis.plot([100*lo,100*hi],[i,i],color=color,linewidth=2)
            axis.plot(100*v,i,"o",color=color)
        axis.set_yticks(range(len(values)),[x[0] for x in values])
        axis.invert_yaxis()
        axis.axvline(0,color="0.5",linewidth=1,linestyle="--")
        axis.set_title(title,loc="left",fontsize=12)
        axis.set_xlabel(label)
        axis.spines[["top","right","left"]].set_visible(False)
        axis.grid(axis="x",alpha=.18)
        axis.margins(y=.15)
    panel(left,vals,"Held-out token savings","Reduction relative to dense (%)","#006b74")
    vals=[]
    for m in ("1.7B",*MODELS):
        r=summary["private"][m]["dense"]
        vals.append((m+("*" if m=="1.7B" else ""),r["agentroute_accuracy_difference"],r["paired_question_bootstrap_95"]))
    panel(right,vals,"Private-clue accuracy","AgentRoute minus dense (percentage points)","#9c4221")
    fig.suptitle("AgentRoute and dense communication",fontweight="bold",fontsize=15)
    fig.savefig(OUT/"quality_effects.png",dpi=200)
    plt.close(fig)


def write_report(d,s):
    h=d["historical_heldout"]["study"]
    closure=d["closure"]
    sections=["# AgentRoute paper results","8 December 2026",
        "AgentRoute reduced tokens and network traffic relative to dense communication in the tested panels. "
        "The advantage depended on what agents needed to share. With Qwen3-14B, selective communication gave fewer workers a path to both clue owners, and final-answer accuracy fell sharply.",
        "## Study coverage",
        table(["Measurement","Accepted","Revised target"],[(label,f"{sum(d['coverage'][key].values()):,}",f"{n:,}") for key,label,n in (
            ("live","E1/E2 · live multi-agent load and scaling",540),("e3","E3 · private-clue trials",2016),
            ("e4","E4 · fault and control cells",180),("e5","E5 · fresh reproducibility trials",24),
            ("transport","Physical two-host transport cases",84),("heldout","Held-out method/question/seed evaluations",1350))]+[
            ("Total",f"{d['saved_primary']:,}",f"{closure['current_study_target']:,}")]),
        "The original target was 4,200. Collection closed at 84 of 90 planned transport cases. The six omitted cases were all three AgentRoute–dense repetitions at 16 agents on the low-load constrained link. The 191 missing held-out rows comprise 8B CARD (31), 8B AgentNet (40), and 14B SafeSieve, CARD and AgentNet (40 each). The missing methods cannot be ranked against a complete field. Historical 1.7B results below have their own denominators.",
        "## Held-out MMLU and BIG-Bench Hard",
        "The frozen comparison contains 28 MMLU and 12 BBH questions per model. Each row pairs the same questions and uses every jointly scored, metered AgentRoute–dense pair. Accuracy differences are AgentRoute minus dense. Token saving is one minus the ratio of total online inference tokens on those pairs. AR denotes AgentRoute.",
        quality_table(s["frozen"]),
        "Sampling uncertainty is large. Three of the four token-saving intervals exclude zero. The 14B MMLU interval includes both higher and lower token use. All four adjusted accuracy p-values are 1.000. Population accuracy equivalence and noninferiority remain unestablished.",
        "### Sensitivity to using every available primary-seed question",
        "These rows include the frozen subset. They are a sensitivity analysis on overlapping observations. At 14B, dense has results for 17 of the 50 available BBH questions. Both models have complete 100-question MMLU comparisons. On the wider 14B MMLU panel the estimated token saving falls to 2.7%.",
        quality_table(s["available"]),
        "### Historical Qwen3-1.7B held-out panel",
        table(["Dataset","Correct, AR / dense","N","Accuracy Δ, pp [95% CI]","Holm p","Tokens saved, % [95% CI]"],[
            (ds.upper(),f"{p['summaries']['cascade']['correct']} / {p['summaries']['dense']['correct']}",
             r["n"],interval(r["difference"],r["paired_conservative_ci95"]),f"{r['holm_p']:.3f}",
             interval(r["token_saving"],r["token_saving_paired_stratified_ci95"]))
            for ds in DATASETS for p in [h["primary"][ds]] for r in [p["paired"]["dense"]]]),
        "The historical package contains 1,540 held-out evaluations, including controls and repeated seeds. The 100 MMLU and 50 BBH primary-question totals, correct counts and online token totals were checked against the archived question rows for all eight methods. Historical token intervals use the archived stratified bootstrap. Against the historical AgentNet adaptation, AgentRoute used 47.7% fewer MMLU tokens and answered 63/100 correctly versus 76/100 for AgentNet (Holm p = 0.0164).",
        "## E1/E2 · live multi-agent load and scaling",
        "The 540 cells cover Qwen3-8B and 14B, two link profiles, 4/8/16 agents, three offered rates, five policies and three repetitions. For each model, 16 of the 18 load/agent/link conditions had at least one AgentRoute–dense repetition on a matched allocation.",
        table(["Model","Conditions with lower HTTP body bytes","Conditions with lower completed-request p95","Correct answers within 10 s per second (higher / tied / lower)"],[
            (m,f"{s['live'][m]['delivered_body_bytes']['lower']}/16",f"{s['live'][m]['p95_completed_s']['lower']}/16",
             " / ".join(str(s["live"][m]["correct_within_10s_per_second"][k]) for k in ("higher","same","lower"))) for m in MODELS]),
        "At 16 agents and two offered queries/s on the constrained link, each model had one comparable repetition. Of 128 offered queries, 8B completed 25 with AgentRoute versus 16 with dense. At 14B those counts were 8 versus 11. Neither method returned a correct answer within ten seconds in either matched run. The latency percentile includes completed requests only, so drops and errors matter to its interpretation.",
        f"The earlier 1.7B panel recorded 270 live cells. Its independent comparison table showed lower mean peer-relay HTTP payload bytes in {s['historical_live_bytes_lower']}/{s['historical_live_dense_conditions']} matched load/agent/link conditions versus dense. These historical cells are separate from the 540 above.",
        "## Physical transport · two-host replay",
        "Receiver-side packet captures measure IP traffic per offered query. The replay sends recorded payloads and measures network delivery independently of inference. The table averages only matched repetitions. Goodput is timely query delivery, measured in queries/s. Percentage savings compare mean bytes per offered query on those matched repetitions.",
        table(["Agents","Link","Pairs","Receiver bytes/query AR / dense","Bytes saved, %","Delivery goodput AR / dense","Failure Δ, pp","Recorded p95 Δ, s"],[
            (r["agents"],r["link"],b["n"],f"{b['agentroute']:,.0f} / {b['dense']:,.0f}",f"{100*(1-b['agentroute']/b['dense']):.1f}",
             f"{g['agentroute']:.2f} / {g['dense']:.2f}",f"{100*r['failure_fraction']['delta']:+.1f}",f"{r['p95_recorded_latency_s']['delta']:+.2f}")
            for r in s["physical"] for b in [r["receiver_ip_bytes_per_offered_query"]] for g in [r["delivery_goodput_queries_per_s"]]]),
        "All six measured high-load settings used fewer IP bytes per offered query. Timely delivery improved at 4 and 8 agents on the constrained link. At 16 agents on that link both achieved zero timely deliveries. With only one or two matched repetitions per setting, the system-level differences are descriptive. Individual requests within a replay share its hardware and load.",
        "## E3 · private information and component ablations",
        "Each model saw 48 two-clue questions at three seeds. Each of four workers initially had only its assigned information. Receiving both clues can require communication. The analysis keeps all three seeds of a question together.",
        table(["Model","Correct, AR / dense (each /144)","Accuracy Δ, pp [95% CI]","Holm p","Tokens saved, %","Recipient paths to both owners, AR / dense (each /576)","Correct initial candidate lost, AR / dense"],[
            (m,f"{a['correct']} / {b['correct']}",interval(b["agentroute_accuracy_difference"],b["paired_question_bootstrap_95"]),f"{b['holm_p']:.4f}",
             f"{100*(1-a['mean_tokens']/b['mean_tokens']):.1f}",f"{a['recipients_with_paths_from_both_clue_owners']} / {b['recipients_with_paths_from_both_clue_owners']}",
             f"{a['initial_correct_candidate_lost']}/{a['had_initial_correct_candidate']} / {b['initial_correct_candidate_lost']}/{b['had_initial_correct_candidate']}")
            for m in ("1.7B",*MODELS) for a,b in [(s["private"][m]["cascade"],s["private"][m]["dense"])]]),
        "The 14B dense comparison used A100 hardware for both arms in all 144 paired trials. AgentRoute used 18.5% fewer tokens, yet scored 43.1% versus 97.9%. Only 162 of 576 AgentRoute recipient revisions had a path to both clue owners. Dense provided such paths in all 576. The path count measures access to an owner's report. Establishing that the recipient understood the clue would require content-level evidence. At 8B, 82/144 AgentRoute–dense trial pairs used different GPU types across arms, which qualifies this model-specific comparison.",
        "At 8B, removing the dissent filter raised accuracy from 57/144 to 74/144 (Holm p = 0.0102). At 14B the same ablation reached 74/144 and dense reached 141/144. Missing communication paths and loss of a correct initial candidate are two observable failure modes.",
        table(["Private-clue policy","1.7B historical correct /144","8B correct /144","14B correct /144"],
              [(NAMES[k],*(s["private"][m][k]["correct"] for m in ("1.7B",*MODELS))) for k in s["private"]["8B"]]),
        "## E4 · fault handling",
        "All 180 cells were recovered across three model sizes. The constrained-link table gives the change in correct answers per offered request, in percentage points, for four agents at 0.5 offered queries/s. Parentheses show the number of matched repetitions. The normal row provides a control for the four fault scenarios.",
        table(["Scenario","1.7B Δ, pp (n)","8B Δ, pp (n)","14B Δ, pp (n)"],[
            (label,*(f"{100*s['faults'][m][k]['delta']:+.1f} ({s['faults'][m][k]['n']})" for m in ("1.7B",*MODELS)))
            for k,label in (("normal","Normal"),("burst","Burst"),("slow","Slow worker"),("unavailable_once","Worker briefly unavailable"),("middleware","Middleware"))]),
        "The fault results vary by model and scenario. Under burst load AgentRoute lost 10.4 percentage points versus dense at 8B and gained 2.1 points at 14B.",
        "## E5 · repeatability",
        f"Fresh runs matched the original final answer on 12/12 trials at 8B and 12/12 at 14B. The separate historical 1.7B audit recorded {s['historical_repeat_matches']}/{s['historical_repeat_total']} matches. Each current repeat was rejoined to its original by receipt digest, and its answer was independently parsed. Answer agreement covers the selected repeat cases, including any consistently wrong answers.",
        "## Baselines on the frozen held-out panel",
        "Each populated cell gives correct/scored and mean online tokens per metered question. A dash denotes an unobserved arm. In particular, the 8B CARD result covers nine MMLU questions and has its own paired analysis in the supplement. The named multi-agent baselines are documented adaptations.",
        baseline_table(d),
        "Single-agent inference used the fewest online tokens on every populated comparison panel, about 329–411 per question. AgentRoute used 2,318–3,624.",
        "## Statistical methods and evidence",
        "Held-out accuracy uses two-sided exact McNemar tests with Holm correction across seven baseline hypotheses within each model and dataset. The displayed 95% accuracy intervals bound paired gains and losses with simultaneous Clopper–Pearson intervals under an independent-question sampling assumption. They provide a sensitivity interval even when both methods answer every question identically. Benchmark questions were selected, so inference to the full benchmarks remains conditional.",
        "Held-out token intervals resample common questions 5,000 times and recompute the ratio of token sums. They are pointwise percentile intervals with seed 817. Tokens cover metered online inference, excluding warm-up and offline fitting. For E3, the bootstrap resampled 48 question clusters 10,000 times. Paired sign flips were performed at the question level, with Holm adjustment over six policy comparisons per model.",
        "Systems contrasts match policy arms on condition, repetition, cohort, sender shard and receiver. Across all comparators, 251 live, 76 fault and 19 physical pairs met this rule. A further 181, 14 and 29 respectively had different allocations. Each condition had at most three matched repetitions, giving a smallest attainable two-sided sign-flip p-value of 0.25 with three repetitions. Direction counts summarize observed settings only.",
        f"The local rerun checked {d['integrity']['receipts']['primary']:,} primary receipts, seven reference-only receipts and {d['integrity']['unique_files']:,} referenced files by size and SHA-256. It recalculated traffic from all 84 packet captures, scored E3 from worker text, checked the E5 joins and verified the archived 1.7B package digest. The 1,159 current held-out rows comprise 449 frozen comparison rows, 596 additional primary-seed rows and 114 seed-sensitivity rows. Additional and repeated rows are retained in the machine-readable export.",
        "## Wording for the paper",
        "“Across the tested high-load configurations, AgentRoute reduced receiver IP bytes per offered query relative to dense communication. Savings translated into higher timely delivery at four and eight agents on a constrained link. On a private-information task with Qwen3-14B, however, AgentRoute reduced access to complementary clues and accuracy fell by 54.9 percentage points. The benefit of selective communication depended on the information the task required agents to exchange.”",
        "The accompanying figure shows pointwise 95% question-bootstrap intervals. An asterisk marks the separate historical 1.7B cohort. Private-clue intervals keep seeds together.",
        "![AgentRoute token savings and private-clue accuracy differences](quality_effects.png)",
        "## Reproducing this analysis",
        "From the study workspace with the archived evidence present, run `python work/modal_l40s/paper_analysis.py` followed by `python work/modal_l40s/paper_report.py`. The first command verifies receipts and rebuilds the main statistics. The second writes the tables, figure and this report. Both commands run locally. The writing package contains the reports, analysis outputs and these two scripts. The raw study evidence remains in its original workspace folders."]
    (OUT/"PAPER_RESULTS.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


def baseline_table(d):
    rows=[]
    for k in ("cascade","dense","no_comm","single","safesieve","card","selforg","agentnet"):
        cells=[]
        for m in MODELS:
            for ds in DATASETS:
                r=next(a for a in d["heldout"]["arms"] if (a["model"],a["dataset"],a["method"])==(m,ds,k))
                cells.append(f"{int(r['correct'])}/{r['scored']}, {r['mean_online_tokens']:,.0f}" if r["scored"] else "—")
        rows.append([NAMES[k],*cells])
    return table(["Method","8B MMLU","8B BBH","14B MMLU","14B BBH"],rows)


def main():
    d=read(OUT/"statistics.json")
    s=make_summary(d)
    (OUT/"paper_tables.json").write_text(json.dumps(s,indent=2,allow_nan=False),encoding="utf-8")
    write_report(d,s)
    draw_figure(s,d["historical_heldout"]["study"])
    print("Wrote paper report, tables and figure to", OUT)


if __name__=="__main__":
    main()
