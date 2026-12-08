"""Verify the complete physical transport matrix and report matched effects."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import modal
from base_images import APP, BUNDLE, COHORT, LOCAL, RESOURCE_DIR
from campaign_statistics import analyze, final_comparisons, markdown, system_statistics
from export_evidence import assignments, evidence_cohorts, export
from finish_cpu_transport import LABELS, OUT, billing
from measurement_limit import admission_folder, digest, execution_plan, read
from observe import inspect as inspect_job, inventory
from submit import write


def fetch_current(plan, registry):
    with ThreadPoolExecutor(9) as pool:
        shards=dict(pool.map(inspect_job,[(label,j,registry) for label,j in plan["jobs"].items()]))
    tasks=[]
    for label,row in shards.items():
        vol=modal.Volume.from_name(APP+"-"+label)
        for stage,keys in row["accepted"].items():
            tasks.extend((vol,LOCAL/"evidence"/COHORT/label,row["model"],stage,k,False) for k in keys)
    with ThreadPoolExecutor(9) as pool:
        totals=Counter(panel for panel,_ in pool.map(export,tasks))
    print("Exported receipt-verified results",dict(totals),flush=True)
    return shards,totals


def main():
    scope=execution_plan(LOCAL)
    plan=read(scope)
    registry=admission_folder(LOCAL,scope)
    # Retrieve already-accepted results while the long CPU jobs are running.
    fetch_current(plan,registry)
    while True:
        if all("ended_utc" in read(OUT/(label+".json")) for label in LABELS):
            break
        time.sleep(45)
    if any(read(OUT/(label+".json")).get("sender_exit")!=0 for label in LABELS):
        raise RuntimeError("At least one sender stopped before confirming its results")
    shards,totals=fetch_current(plan,registry)
    if totals["transport"]!=48:
        raise ValueError("Incomplete transport receipts from this workspace")
    # The original GPU supervisors failed on billing. Accepted measurements stay
    # associated with their original volume even after a CPU-only retry.
    write(registry/"progress.json",dict(utc=max(read(OUT/(label+".json"))["ended_utc"] for label in LABELS),shards=shards,
          accepted=plan["previous"]+sum(totals.values()),expected=plan["expected"]))
    write(LOCAL/"evidence"/COHORT/"export.json",dict(cohort=COHORT,verified=dict(totals),reference_only=0,errors=[]))
    stats=analyze(scope,evidence_cohorts(scope))
    physical=[r for r in stats["systems"]["cells"] if r["panel"]=="transport"]
    roster={t["task_id"] for t in read(BUNDLE/"inputs/transport_input.json")["tasks"]}
    if {r["key"] for r in physical}!=roster or len(physical)!=90:
        raise ValueError("Physical cases differ from the 90 frozen task IDs")
    retries=[]
    for label in LABELS:
        job=read(OUT/(label+".json"))
        for key in plan["jobs"][label]["targets"]["transport"]:
            root=LOCAL/"evidence"/COHORT/label
            receipt=read(root/f"runs/shared/transport/accepted/{key}.json")
            if receipt["peer"]!=job["receiver"]:
                raise ValueError("The matched case has a different receiver")
            calibration=next(f for f in receipt["files"] if f["path"].endswith("/validation.json"))
            c=read(root/calibration["path"])
            if not(c["passed"] and c["peer"]==job["receiver"] and 35<=c["added_ms"]<=65 and 8.5<=c["upload_mbit_s"]<=11.5):
                raise ValueError("Calibration failed")
            capture=next(f for f in receipt["files"] if f["path"].endswith("/receiver.pcap"))
            if capture["bytes"]<=24 or capture["sha256"]!=receipt["capture_sha256"] or digest(root/capture["path"])!=capture["sha256"]:
                raise ValueError("Capture failed integrity checks")
            retries.append(dict(key=key,label=label,receiver=job["receiver"],capture_sha256=capture["sha256"],
                                capture_bytes=capture["bytes"],added_ms=c["added_ms"],upload_mbit_s=c["upload_mbit_s"]))
    active=[b for b in inventory(read(RESOURCE_DIR/"launch.json")["app_id"]) if not b["ended"] and not b["status"]]
    if active:raise RuntimeError("Owned sandboxes still active")
    spent,_=billing()
    details=system_statistics(physical)
    write(OUT/"transport-statistics.json",dict(cases=len(physical),retries=retries,**details))
    write(OUT/"statistics.json",stats)
    left={}
    for label,j in plan["jobs"].items():
        targets={s:sorted(set(ks)-set(shards[label]["accepted"].get(s,[]))) for s,ks in j["targets"].items()}
        if any(targets.values()):left[label]={**j,"targets":targets}
    write(OUT/"coverage.json",dict(saved=stats["saved_primary"],expected=plan["expected"],transport=90,
          remaining=plan["expected"]-stats["saved_primary"],remaining_jobs=left,active_sandboxes=active,
          gross_usage_usd_at_verification=str(spent),paired_allocation=read(OUT/"admission.json")))
    report=["# Physical transport results","",
        "All 90 frozen cases have accepted measurements. The final six cases used three dedicated CPU sender–receiver pairs. Each pair ran AgentRoute and dense communication at 16 agents and 0.25 offered requests per second on a constrained link. Both methods shared the same receiver within each repetition. The retry used one CPU core and 1 GiB for each sender and half a core and 768 MiB for each receiver. Interpret these results in light of the smaller allocation.","",
        "Paired differences below are AgentRoute minus dense. The mean uses only repetitions with both methods on the same allocation.","",
        "| Agents | Link | Load | Matched repetitions | Goodput difference (queries/s) | Failure difference (pp) | Receiver bytes difference per query | p95 latency difference (s) |",
        "|---:|---|---|---:|---:|---:|---:|---:|"]
    for n in (4,8,16):
        for mode in ("ordinary","constrained"):
            for load in ("low","high"):
                condition=["transport","shared","transport_scaling",n,mode,load]
                rs={r["metric"]:r for r in details["paired"] if r["condition"]==condition and r["other"]=="dense"}
                def fmt(metric,scale,places):
                    return f"{rs[metric]['mean_difference']*scale:+,.{places}f}" if metric in rs else "—"
                reps=len(rs.get("delivery_goodput_queries_per_s",{}).get("repetitions",[]))
                report.append(f"| {n} | {mode} | {load} | {reps} | {fmt('delivery_goodput_queries_per_s',1,3)} | "
                              f"{fmt('failure_fraction',100,2)} | {fmt('receiver_ip_bytes_per_offered_query',1,0)} | "
                              f"{fmt('p95_recorded_latency_s',1,3)} |")
    report+=["","The three repetitions permit a minimum two-sided exact sign-flip p-value of 0.25. "
             "The per-repetition differences, unmatched allocations and sign-flip results are in transport-statistics.json.",""]
    (OUT/"TRANSPORT_RESULTS.md").write_text("\n".join(report),encoding="utf-8")
    (OUT/"STUDY_RESULTS_TO_DATE.md").write_text(markdown(stats)+final_comparisons(stats),encoding="utf-8")
    print("Verified 90/90 physical cases. Study totals",stats["saved_primary"],"/",plan["expected"],flush=True)


if __name__=="__main__":
    main()
