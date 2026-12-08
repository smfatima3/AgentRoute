"""Analyze the frozen capped study using the saved primary receipt from each run."""
from collections import Counter, defaultdict
import itertools
import math
import random
from statistics import mean
import sys

from base_images import BUNDLE, COVERAGE_FILE, FINAL_EXPORT, LOCAL, RESULTS_DIR
from export_evidence import assignments, evidence_cohorts, safe_path
from measurement_limit import digest, execution_plan, read
from submit import write

sys.path.insert(0, str(BUNDLE / "runner"))
from report import pcap_bytes, summarize_events


METHODS = ("cascade", "dense", "no_comm", "single", "safesieve", "card", "selforg", "agentnet")


def paired_estimate(differences):
    if not differences:
        return {"n": 0}
    rng = random.Random(817)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(5000))
    return {"n": n, "mean_difference": mean(differences),
            "paired_question_bootstrap_95": [samples[124], samples[4874]]}


def mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / (2**n))


def heldout_statistics(rows, selected):
    blocks = defaultdict(dict)
    for row in rows:
        if row["group"] not in ("main_mmlu", "short_bbh") or row["question"] not in selected:
            continue
        block = blocks[row["model"], row["dataset"], row["method"]]
        if row["question"] in block:
            raise ValueError("Multiple primary rows for a frozen question and method")
        block[row["question"]] = row
    summaries, comparisons = [], []
    for model, dataset in sorted({(m, d) for m, d, _ in blocks}):
        ref = blocks[model, dataset, "cascade"]
        family = []
        for method in METHODS:
            arm = blocks[model, dataset, method]
            scores = [r["quality"] for r in arm.values() if r["quality"] is not None]
            if any(q not in (0, 1) for q in scores):
                raise ValueError("Expected binary held-out accuracy")
            tokens = [r["tokens"] for r in arm.values() if r["usage_complete"] and r["tokens"] is not None]
            summaries.append(dict(model=model, dataset=dataset, method=method, received=len(arm),
                                  scored=len(scores), correct=sum(scores), accuracy=mean(scores) if scores else None,
                                  metered=len(tokens), mean_online_tokens=mean(tokens) if tokens else None,
                                  status_counts=dict(Counter(r["status"] for r in arm.values()))))
            if method == "cascade":
                continue
            common = sorted(ref.keys() & arm.keys())
            scored = [k for k in common if ref[k]["quality"] is not None and arm[k]["quality"] is not None]
            metered = [k for k in common if ref[k]["usage_complete"] and arm[k]["usage_complete"]
                       and ref[k]["tokens"] is not None and arm[k]["tokens"] is not None]
            diff = [ref[k]["quality"] - arm[k]["quality"] for k in scored]
            wins, losses = diff.count(1), diff.count(-1)
            totals = sum(arm[k]["tokens"] for k in metered)
            row = dict(model=model, dataset=dataset, other=method, common_questions=len(common),
                       accuracy=paired_estimate(diff), wins=wins, losses=losses,
                       exact_mcnemar_p=mcnemar(wins, losses) if scored else None,
                       tokens=paired_estimate([ref[k]["tokens"] - arm[k]["tokens"] for k in metered]),
                       relative_token_reduction=1-sum(ref[k]["tokens"] for k in metered)/totals if totals else None)
            family.append(row)
        # The family contains all seven prespecified comparisons, including any unmeasured arms.
        previous = 0.0
        tested = sorted((r for r in family if r["exact_mcnemar_p"] is not None), key=lambda r:r["exact_mcnemar_p"])
        for rank, row in enumerate(tested):
            previous = max(previous, min(1.0, (len(family)-rank)*row["exact_mcnemar_p"]))
            row["holm_accuracy_p"] = previous
        comparisons.extend(family)
    return {"selected_questions": sorted(selected), "question_counts":dict(Counter(q.split("/")[0] for q in selected)),
            "arms":summaries, "paired":comparisons, "all_heldout_rows":rows}


def system_statistics(cells):
    conditions = defaultdict(dict)
    for cell in cells:
        group = (cell["panel"], cell["model"], *cell["condition"], cell["rep"])
        arms = conditions[group]
        if cell["method"] in arms:
            raise ValueError("Repeated method and system condition")
        arms[cell["method"]] = cell
    differences = defaultdict(list)
    compatibility = Counter()
    for group, arms in conditions.items():
        ref = arms.get("cascade")
        if not ref:
            continue
        for method, other in arms.items():
            if method == "cascade":
                continue
            matched = all(ref[k] == other[k] for k in ("cohort","shard","receiver"))
            compatibility[group[0], "matched" if matched else "different_allocation"] += 1
            if not matched:
                continue
            for metric, value in ref["metrics"].items():
                baseline = other["metrics"].get(metric)
                if value is not None and baseline is not None:
                    differences[group[:-1],method,metric].append((group[-1],value-baseline))
    paired = []
    for (condition, method, metric), items in sorted(differences.items()):
        items.sort()
        ds = [d for _,d in items]
        exact = None
        if len(ds) == 3:
            exact = sum(abs(sum(a*b for a,b in zip(ds,signs))) >= abs(sum(ds))-1e-10
                        for signs in itertools.product((-1,1),repeat=3))/8
        paired.append(dict(condition=list(condition),other=method,metric=metric,
                           repetitions=[r for r,_ in items],differences=ds,
                           mean_difference=mean(ds),exploratory_exact_sign_flip_p=exact))
    return {"cells":cells, "paired":paired,
            "pair_coverage":[dict(panel=k[0],allocation=k[1],pairs=n) for k,n in sorted(compatibility.items())]}


def analyze(scope, cohorts):
    seen = set()
    coverage = defaultdict(Counter)
    heldout, cells = [], []
    transport = {t["task_id"]:t for t in read(BUNDLE/"inputs/transport_input.json")["tasks"]}
    for cohort in cohorts:
        for label, (_, model, stages, _) in assignments(cohort).items():
            base = LOCAL / "evidence" / cohort / label
            for panel, keys in stages.items():
                for key in keys:
                    unit = panel,model,key
                    if unit in seen:
                        raise ValueError("Duplicate primary measurement")
                    seen.add(unit)
                    coverage[panel][cohort] += 1
                    receipt = read(safe_path(base, f"runs/{model}/{panel}/accepted/{key}.json"))
                    if (receipt["stage"],receipt["model"],receipt["key"]) != unit:
                        raise ValueError("Receipt identity differs from the frozen roster")
                    if panel in ("e3","e5"):
                        continue
                    source = receipt["files"][0]
                    path = safe_path(base,source["path"])
                    if digest(path) != source["sha256"]:
                        raise ValueError("Measurement digest differs from the committed receipt")
                    raw = read(path)
                    if panel == "heldout":
                        t = raw["task"]
                        if t["task_id"] != key:
                            raise ValueError("Held-out task mismatch")
                        heldout.append(dict(cohort=cohort,model=model,key=key,group=t["group"],dataset=t["dataset"],
                                            question=t["question_id"],method=t["method"],seed=t["seed"],quality=raw["quality"],
                                            status=raw["status"],tokens=raw["total_online_tokens"],usage_complete=raw["usage_complete"]))
                        continue
                    if panel == "transport":
                        t = transport[key]
                        condition = [t["group"], t["agents"], t["mode"], t["load"]]
                        method, rep = t["method"], t["repetition"]
                        capture = receipt["files"][1]
                        if capture["sha256"] != receipt["capture_sha256"] or raw["unfinished"] or raw["scheduled"] < 1000:
                            raise ValueError("Incomplete physical transport record")
                        metrics = {k:raw[k] for k in ("scheduled","completed_per_s","delivery_goodput_queries_per_s",
                                                       "failure_fraction","all_http_body_bytes")}
                        metrics["receiver_ip_bytes"] = pcap_bytes(safe_path(base,capture["path"]))
                        metrics["receiver_ip_bytes_per_offered_query"] = metrics["receiver_ip_bytes"] / raw["scheduled"]
                        lat = sorted(raw["latencies_s"])
                        metrics["p95_recorded_latency_s"] = lat[math.ceil(.95*len(lat))-1] if lat else None
                    elif panel in ("e4","live"):
                        condition = [raw["mode"],raw["n"],raw["rate"],raw["scenario"]]
                        method, rep = raw["method"],raw["rep"]
                        metrics = summarize_events(raw)
                    else:
                        raise ValueError("Unknown study panel "+panel)
                    cells.append(dict(panel=panel,model=model,cohort=cohort,shard=label,receiver=receipt["peer"],
                                      key=key,condition=condition,method=method,rep=rep,metrics=metrics))
    frozen = read(LOCAL/"RESUME_PLAN.json")
    audits = {m:read(LOCAL/"cutoff"/(m+"-quality-audit.json")) for m in ("8B","14B")}
    if sum(a["independently_scored_e3"] for a in audits.values()) != sum(coverage["e3"].values()):
        raise ValueError("E3 input coverage differs from the independent audit")
    if sum(len(a["repeats"]) for a in audits.values()) != sum(coverage["e5"].values()):
        raise ValueError("Repeat input coverage differs from the independent audit")
    return {"scope_sha256":digest(scope), "maximum_primary":frozen["expected"], "saved_primary":len(seen),
            "coverage":dict(coverage),"heldout":heldout_statistics(heldout,set(frozen["heldout_questions"])),
            "systems":system_statistics(cells),"private_clue_and_repeats":audits,
            "earlier_1_7B_study":read(BUNDLE/"inputs/historical.json")}


def markdown(data):
    held = data["heldout"]
    lines = ["# AgentRoute experiment results","",
             f"{data['saved_primary']:,} of {data['maximum_primary']:,} unique primary measurements were saved.","",
             "| Panel | Saved |","|---|---:|"]
    lines += [f"| {p} | {sum(c.values()):,} |" for p,c in sorted(data["coverage"].items())]
    lines += ["","## Held-out accuracy and online tokens","",
              "The frozen comparison selected 28 MMLU questions and 12 BBH questions for each model. Token means use rows with complete online usage. The paired analysis in statistics.json uses common questions, reports 95% question-bootstrap intervals, and applies Holm correction to seven exact McNemar tests per dataset and model.","",
              "| Model | Dataset | Method | Correct / scored | Metered rows | Mean tokens |",
              "|---|---|---|---:|---:|---:|"]
    for r in held["arms"]:
        tok = f"{r['mean_online_tokens']:,.0f}" if r["metered"] else "—"
        method = "AgentRoute" if r["method"] == "cascade" else r["method"]
        lines.append(f"| {r['model']} | {r['dataset'].upper()} | {method} | {int(r['correct'])}/{r['scored']} | {r['metered']} | {tok} |")
    lines += ["","## Private-clue quality and reproducibility",""]
    for model,a in data["private_clue_and_repeats"].items():
        ours, dense = (a["e3_statistics"][k] for k in ("cascade","dense"))
        lines.append(f"- On {model}, AgentRoute answered {ours['correct']}/{ours['n_runs']} private-clue trials correctly and dense communication answered {dense['correct']}/{dense['n_runs']} correctly. Fresh repeat answers matched in {a['repeat_answer_matches']}/{len(a['repeats'])} cases.")
    lines += ["","## Live load, fault handling and physical transport","",
              "The statistics file records offered requests, completed calls, failures, goodput and completed-request latency for each live or fault cell. The physical transport experiments replay recorded payloads between a sender and receiver, measure delivery goodput and capture receiver IP bytes.","",
              "The high-load scaling results below give mean paired differences, AgentRoute minus dense. Positive goodput means more delivered queries per second. Negative byte counts mean less receiver IP traffic per offered query.","",
              "| Agents | Link | Matched repetitions | Goodput difference (queries/s) | Failure difference (pp) | Receiver bytes difference per query |",
              "|---:|---|---:|---:|---:|---:|"]
    paired = data["systems"]["paired"]
    for n in (4,8,16):
        for mode in ("ordinary","constrained"):
            condition = ["transport","shared","transport_scaling",n,mode,"high"]
            rows = {r["metric"]:r for r in paired if r["condition"]==condition and r["other"]=="dense"}
            if not rows:
                lines.append(f"| {n} | {mode} | 0 | — | — | — |")
                continue
            rate = rows["delivery_goodput_queries_per_s"]
            failure = rows["failure_fraction"]["mean_difference"]
            traffic = rows["receiver_ip_bytes_per_offered_query"]["mean_difference"]
            lines.append(f"| {n} | {mode} | {len(rate['repetitions'])} | {rate['mean_difference']:+.3f} | {100*failure:+.1f} | {traffic:+,.0f} |")
    lines += ["","The table below reports the constrained-link live cells at 16 agents and two offered queries per second, together with fault cells in which an agent was slow or briefly unavailable. Differences use the same AgentRoute-minus-dense convention.","",
              "| Panel | Model | Scenario | Matched repetitions | Correct per offered request, difference (pp) | Correct within 10 s, difference (queries/s) |",
              "|---|---|---|---:|---:|---:|"]
    for r in paired:
        if r["other"]!="dense" or r["metric"]!="correct_per_offered":
            continue
        panel,model,mode,n,rate,scenario = r["condition"] if r["condition"][0] in ("live","e4") else ("",)*6
        if mode!="constrained" or not ((panel=="live" and n==16 and rate==2) or
                                       (panel=="e4" and scenario in ("slow","unavailable_once"))):
            continue
        timely = next(p for p in paired if p["condition"]==r["condition"] and p["other"]=="dense"
                      and p["metric"]=="correct_within_10s_per_second")
        lines.append(f"| {panel} | {model} | {scenario} | {len(r['repetitions'])} | {100*r['mean_difference']:+.1f} | {timely['mean_difference']:+.3f} |")
    h = data["earlier_1_7B_study"]
    lines += ["","Paired system differences match the model, condition, repetition, cohort, sender shard and receiver. Each condition has at most three repetitions. The smallest attainable two-sided sign-flip p-value with three repetitions is 0.25. Generalization beyond these loads, agent counts and network conditions requires further evidence.","",
              "## Earlier 1.7B evidence","",
              f"The earlier study separately recorded {h['live_cells']} live cells, {h['private_rows']:,} private-clue records, {h['e5_repeats']} fresh repeats and {h['heldout_rows']:,} held-out evaluations. The capped study counts in this report exclude these historical totals.",""]
    return "\n".join(lines)


def final_comparisons(data):
    rows = ["", "## Paired held-out comparisons", "",
            "Each comparison uses the same selected questions for AgentRoute and the named baseline. "
            "Accuracy differences are percentage points. A positive token saving means AgentRoute used fewer online tokens. "
            "The confidence intervals resample questions. The adjusted p-values use exact McNemar tests with Holm correction within each model and benchmark.", "",
            "| Model | Benchmark | Baseline | Scored pairs | Accuracy difference (95% CI), pp | Adjusted p | Metered pairs | Mean tokens saved (95% CI) | Tokens saved, % |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def estimate(stat, factor, digits):
        if not stat.get("n"):
            return "—"
        lo, hi = sorted(factor * bound for bound in stat["paired_question_bootstrap_95"])
        value = factor * stat["mean_difference"]
        return f"{value:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
    for r in data["heldout"]["paired"]:
        p = r.get("holm_accuracy_p")
        adjusted = "—" if p is None else f"{p:.3f}"
        relative = r.get("relative_token_reduction")
        saving = "—" if relative is None else f"{100 * relative:+.1f}"
        accuracy, tokens = r["accuracy"], r["tokens"]
        rows.append(f"| {r['model']} | {r['dataset'].upper()} | {r['other']} | {accuracy['n']} | "
                    f"{estimate(accuracy,100,1)} | {adjusted} | {tokens['n']} | {estimate(tokens,-1,0)} | {saving} |")
    rows += ["", "## Physical transport latency under high load", "",
             "Each difference is AgentRoute minus dense on the same sender and receiver. "
             "The p95 is calculated from recorded request latencies within each case. The table reports the mean difference across matched repetitions.", "",
             "| Agents | Link | Matched repetitions | Difference in p95 latency, seconds |",
             "|---:|---|---:|---:|"]
    for n in (4, 8, 16):
        for mode in ("ordinary","constrained"):
            condition = ["transport","shared","transport_scaling",n,mode,"high"]
            match = next((r for r in data["systems"]["paired"] if r["condition"]==condition
                          and r["other"]=="dense" and r["metric"]=="p95_recorded_latency_s"), None)
            count = len(match["repetitions"]) if match else 0
            delta = f"{match['mean_difference']:+.3f}" if match else "—"
            rows.append(f"| {n} | {mode} | {count} | {delta} |")
    rows += ["", "Matched transport, live and fault comparisons retain the allocation used for each arm. "
             "All accepted system cases and the number of comparisons split across allocations are recorded in statistics.json.", ""]
    return "\n".join(rows)


def main():
    scope = execution_plan(LOCAL)
    out = RESULTS_DIR
    checkpoint = read(out/COVERAGE_FILE)
    data = analyze(scope,evidence_cohorts(scope))
    if data["saved_primary"] != checkpoint["saved"] or any(
            sum(data["coverage"][p].values())!=row["accepted"] for p,row in checkpoint["per_panel"].items()):
        raise ValueError("Statistics differ from verified checkpoint totals")
    if FINAL_EXPORT:
        frozen = read(LOCAL/"RESUME_PLAN.json")
        for panel, spec in frozen["panels"].items():
            if sum(data["coverage"][panel].values()) != spec["target"]:
                raise ValueError("Incomplete final panel: "+panel)
        system_cells = data["systems"]["cells"]
        transport = {c["key"] for c in system_cells if c["panel"] == "transport"}
        if transport != {t["task_id"] for t in read(BUNDLE/"inputs/transport_input.json")["tasks"]}:
            raise ValueError("Missing or unexpected physical transport cases")
        expected_live = {f"{mode}/{rep}/cell-{i:02d}" for mode in ("ordinary","constrained")
                         for rep in range(3) for i in range(45)}
        for model in ("8B","14B"):
            if {c["key"] for c in system_cells if c["panel"] == "live" and c["model"] == model} != expected_live:
                raise ValueError("Incomplete live multi-agent panel for "+model)
    write(out/"statistics.json",data)
    report = markdown(data)
    if FINAL_EXPORT:
        report += final_comparisons(data)
    (out/"RESULTS.md").write_text(report,encoding="utf-8")
    print("Analyzed",data["saved_primary"],"unique primary measurements.")


if __name__ == "__main__":
    main()
