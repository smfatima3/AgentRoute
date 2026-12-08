"""Analyze the six Windows-to-Modal replays separately and reconcile case IDs."""
from collections import Counter
import math
import sys
import time
from pathlib import Path

from base_images import BUNDLE, RESOURCE_DIR
from campaign_statistics import final_comparisons, markdown, pcap_bytes, system_statistics
from export_evidence import safe_path
from local_modal_transport import FOLDER, frozen_inputs
from measurement_limit import digest, read
from submit import write


def main():
    baseline=read(RESOURCE_DIR/"transport-only/results-after-stop/statistics.json")
    tasks={t["task_id"]:t for t in read(BUNDLE/"inputs/transport_input.json")["tasks"]}
    old=[c for c in baseline["systems"]["cells"] if c["panel"]=="transport"]
    needed=frozen_inputs()
    if len(old)!=84 or set(tasks)-{c["key"] for c in old} != set.union(*needed):
        raise ValueError("Prior accepted transport roster changed")
    new=[]
    for rep,keys in enumerate(needed):
        root=FOLDER/f"rep-{rep}"
        allocation=read(root/"allocation.json")
        if set(allocation.get("accepted_keys",[]))!=keys or "receiver_exit" not in allocation:
            raise ValueError(f"Incomplete repetition {rep}")
        for key in sorted(keys):
            task=tasks[key]
            r=read(safe_path(root,f"runs/shared/transport/accepted/{key}.json"))
            if (r["key"],r["stage"],r["model"],r["rep"],r["peer"])!=(key,"transport","shared",rep,allocation["receiver"]):
                raise ValueError("Receipt identity differs from the case")
            paths={}
            for f in r["files"]:
                p=safe_path(root,f["path"])
                if digest(p)!=f["sha256"] or p.stat().st_size!=f["bytes"]:raise ValueError("Incorrect evidence digest")
                paths[p.name]=p
            raw=read(paths["metrics.json"])
            validation=read(paths["validation.json"])
            if (not validation["passed"] or validation["peer"]!=r["peer"] or not 35<=validation["added_ms"]<=65
                    or not 8.5<=validation["upload_mbit_s"]<=11.5 or raw["scheduled"]<1000 or raw["unfinished"]):
                raise ValueError("Calibration or request coverage failed")
            if digest(paths["receiver.pcap"])!=r["capture_sha256"]:raise ValueError("Incorrect packet capture")
            metrics={k:raw[k] for k in ("scheduled","completed_per_s","delivery_goodput_queries_per_s","failure_fraction","all_http_body_bytes")}
            metrics["receiver_ip_bytes"]=pcap_bytes(paths["receiver.pcap"])
            if not metrics["receiver_ip_bytes"]:raise ValueError("Empty packet trace")
            metrics["receiver_ip_bytes_per_offered_query"]=metrics["receiver_ip_bytes"]/raw["scheduled"]
            lat=sorted(raw["latencies_s"])
            metrics["p95_recorded_latency_s"]=lat[math.ceil(.95*len(lat))-1] if lat else None
            new.append(dict(panel="transport",model="shared",cohort="local-windows-to-modal",shard=f"rep-{rep}",
                            receiver=r["peer"],key=key,condition=[task["group"],task["agents"],task["mode"],task["load"]],
                            method=task["method"],rep=rep,metrics=metrics))
    stats=system_statistics(new)
    full=baseline.copy()
    full["systems"]=system_statistics([*baseline["systems"]["cells"],*new])
    full["saved_primary"]+=len(new)
    full["coverage"]["transport"]["local-windows-to-modal"]=len(new)
    if full["saved_primary"]!=4009:raise ValueError("Unexpected study total")
    write(FOLDER/"statistics.json",dict(original_cases=len(old),local_cases=len(new),local_systems=stats,
                                        measured_case_ids=sorted(tasks),cohort="Windows-to-Modal"))
    write(FOLDER/"study-statistics-to-date.json",full)
    lines=["# Physical transport results","",
           "All 90 planned case IDs have accepted physical measurements across two network paths. "
           "The existing evidence contains 84 cloud-to-cloud cases. The six remaining cases used the local Windows PC and three Modal CPU receiver allocations. "
           "The original cloud-to-cloud panel remains at 84/90. The new comparisons below cover 16 agents on a constrained link at 0.25 requests per second.","",
           "| Metric | Rep 1 | Rep 2 | Rep 3 | Mean difference | Exact two-sided p |",
           "|---|---:|---:|---:|---:|---:|"]
    for metric,label in (("delivery_goodput_queries_per_s","Goodput, queries/s"),("failure_fraction","Failure fraction"),
                         ("receiver_ip_bytes_per_offered_query","Receiver IP bytes per offered query"),
                         ("p95_recorded_latency_s","p95 recorded latency, seconds")):
        v=next((x for x in stats["paired"] if x["other"]=="dense" and x["metric"]==metric),None)
        vals=dict(zip(v["repetitions"],v["differences"])) if v else {}
        fmt=lambda x:f"{x:+,.3f}" if x is not None else "—"
        pv=v["exploratory_exact_sign_flip_p"] if v else None
        lines.append("| "+" | ".join([label,*[fmt(vals.get(i)) for i in range(3)],
                     fmt(v["mean_difference"] if v else None),f"{pv:.2f}" if pv is not None else "—"])+" |")
    lines+=["","Differences are AgentRoute minus dense. Both methods used the same receiver within a repetition. "
            "Three repetitions allow a minimum two-sided sign-flip p-value of 0.25. "
            "Goodput counts deliveries within five seconds. The latency metric uses completed requests. "
            "Live multi-agent testing remains complete at 540/540. Across the capped study, 191 held-out evaluations remain.",""]
    (FOLDER/"TRANSPORT_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    (FOLDER/"STUDY_RESULTS_TO_DATE.md").write_text(lines[2]+"\n\n"+markdown(full)+final_comparisons(full),encoding="utf-8")
    print("Verified 90 unique physical transport case IDs across the two paths. Study coverage 4009/4200.")


if __name__=="__main__":
    if sys.argv[1:]==["--wait"]:
        for rep,keys in enumerate(frozen_inputs()):
            path=FOLDER/f"rep-{rep}"/"allocation.json"
            while True:
                record=read(path) if path.is_file() else {}
                if record.get("closed_utc"):
                    if set(record.get("accepted_keys",[]))!=keys:
                        raise RuntimeError(f"Inspect the closed receiver for repetition {rep}")
                    break
                time.sleep(45)
    main()
