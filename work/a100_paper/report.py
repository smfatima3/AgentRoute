import collections
import contextlib
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import zipfile
from pathlib import Path
from common import DATA,ROOT,OUT,accepted,directory,panels,plan,read,save,sha,tally,verify_receipt

def independent_score(row):
    from independent_parser import final
    initial=[final(w["text"]) for w in row["initial"]]
    revised=[final(w["text"]) for w in row["revised"]]
    votes=[a or b for a,b in zip(revised,initial)]
    counts=collections.Counter(x for x in votes if x)
    pred=max(counts,key=lambda k:(counts[k],initial.count(k),-votes.index(k))) if counts else None
    prompts="\n".join(w["prompt"] for w in row["initial"])
    index=re.search(r"Your record: The lookup index is (\d)\.",prompts)[1]
    table=re.search(r"Your record: The table maps ([^.]+)\.",prompts)[1]
    gold=dict(pair.split(" to ") for pair in table.split(", "))[index]
    return gold==row["gold"] and pred==row["vote"]["selected_answer"] and (pred==gold)==row["correct"]

def summarize_events(r):
    es=r["events"];ok=[e for e in es if "finish" in e]
    lat=sorted(e["finish"]-e["scheduled"] for e in ok)
    deliveries=[d for e in ok for route in e["routes"] for d in route["deliveries"]]
    tokens=[w["tokens"] for e in ok for w in e["initial"]+e["latest"]]
    return dict(offered=len(es),completed=len(ok),correct_per_offered=sum(e["correct"] for e in ok)/len(es),dropped=sum(bool(e.get("dropped")) for e in es),errors=sum("error" in e for e in es),correct_within_10s_per_second=sum(e["correct"] and e["finish"]-e["scheduled"]<=10 for e in ok)/64,p95_completed_s=lat[math.ceil(.95*len(lat))-1] if lat else None,delivered_body_bytes=sum(2*d["bytes_each_way"] for d in deliveries),completed_call_tokens=sum(t["prompt_tokens"]+t["completion_tokens"] for t in tokens))
def describe(x):
    return {"n":len(x),"mean":statistics.mean(x),"values":x}
def paired_reps(data):
    out={}
    for group,arms in data.items():
        for arm,rr in arms.items():
            if arm=="cascade" or "cascade" not in arms:continue
            ref=arms["cascade"]
            for metric in next(iter(rr.values())):
                if metric in ("raw","bytes"):continue
                ds=[ref[i][metric]-rr[i][metric] for i in range(3) if i in ref and i in rr and ref[i][metric] is not None and rr[i][metric] is not None]
                if not ds:continue
                v=describe(ds)
                if len(ds)==3:
                    v["two_sided_p"]=sum(abs(sum(a*b for a,b in zip(ds,signs)))>=abs(sum(ds))-1e-10 for signs in itertools.product([-1,1],repeat=3))/8
                out[str((group,arm,metric))]=v
    return out
def report():
    status=tally(deep=True)
    reportdir=OUT/"report";reportdir.mkdir(parents=True,exist_ok=True)
    for stage,model in panels():
        folder=directory(stage,model)
        ds=collections.defaultdict(lambda:collections.defaultdict(dict));values=[]
        receipts=[read(p) for p in sorted((folder/"accepted").rglob("*.json"))]
        for rec in receipts:
            raw=read(OUT/rec["files"][0]["path"])
            if stage in ("live","e4"):
                value=summarize_events(raw)
                group=(raw["mode"],raw["n"],raw["rate"],raw["scenario"])
                ds[group][raw["method"]][raw["rep"]]=value
            elif stage=="transport":
                task=next(t for t in read(DATA/"transport_input.json")["tasks"] if t["task_id"]==rec["key"])
                value={k:raw[k] for k in ("completed_per_s","delivery_goodput_queries_per_s","failure_fraction","all_http_body_bytes")}
                # Receiver pcap length includes file/record headers and snaplen truncation.
                value["receiver_ip_bytes"]=pcap_bytes(OUT/rec["files"][1]["path"])
                ds[(task["group"],task["agents"],task["mode"],task["load"])][task["method"]][task["repetition"]]=value
            elif stage=="heldout":
                t=raw["task"]
                value=dict(group=t["group"],dataset=t["dataset"],question=t["question_id"],seed=t["seed"],method=t["method"],accuracy=raw["quality"],tokens=raw["total_online_tokens"],usage_complete=raw["usage_complete"])
            elif stage=="e3":
                value=dict(method=raw["method"],question=raw["question"],seed=raw["seed"],correct=raw["correct"],independent_score_agrees=independent_score(raw))
            else:
                reference=read(accepted("e3",model,rec["key"]))["files"][0]
                original=read(OUT/reference["path"])
                match=raw["vote"]["selected_answer"]==original["vote"]["selected_answer"]
                if rec["reference_sha256"]!=sha(OUT/reference["path"]) or match!=rec["match"]:raise ValueError("E5 reference changed")
                value=dict(match=match,reference=rec["reference_sha256"],independent_score_agrees=independent_score(raw))
            values.append(dict(key=rec["key"],**value))
        path=reportdir/(model+"-"+stage+".json")
        summary={"rows":values,"paired_by_repetition":paired_reps(ds)}
        if stage=="heldout":
            summary["paired_primary"]=paired_questions(values)
        if stage=="e3" and len(receipts)==1008:
            from quality_statistics import analyze
            with tempfile.TemporaryDirectory() as t:
                shard=Path(t)/"shard0";shard.mkdir()
                for rec in receipts:shutil.copyfile(OUT/rec["files"][0]["path"],shard/(rec["key"]+".json"))
                summary["question_cluster_statistics"]=analyze(Path(t))
        if stage in ("e3","e5"):
            summary["independent_score_disagreements"]=[r["key"] for r in values if not r["independent_score_agrees"]]
        if stage=="e5":
            summary["matches"]=sum(r["match"] for r in values)
            marker=folder/"interruption.json"
            if marker.exists():
                locked=read(marker)
                expected=plan(stage,model)[:2]
                if set(locked)!=set(expected) or any(locked[k]!=sha(OUT/read(accepted(stage,model,k))["files"][0]["path"]) for k in expected):raise ValueError("E5 interrupted rows changed")
            elif len(values)==12:raise ValueError("Missing E5 interruption evidence")
        save(path,summary)
    complete=all(r["accepted"]==r["expected"] for r in status.values())
    save(reportdir/"coverage.json",dict(complete=complete,panels=status,historical=read(DATA/"historical.json")))
    lines=["# AgentRoute A100 results","",f"Execution status: {'complete' if complete else 'partial'}.","","| Model | Panel | Accepted | Planned |","|---|---|---:|---:|"]
    for key,row in status.items():
        m,s=key.split("/");lines.append(f"| {m} | {s} | {row['accepted']} | {row['expected']} |")
    lines+=["","Prior Modal measurements and the historical MMLU/BBH comparison are in prior_evidence.zip. AWS-only receipts are unverified here. Repetitions on the current hardware share the reported allocation and link. Systems p-values are exploratory and have coarse resolution at three windows. The transport replay contains no inference and uses earlier BBH message traces. Live results report conditional latency and completed-call tokens alongside errors, drops and all offered requests. Model accuracy, token savings and congestion relief require inspection of their respective paired estimates."]
    for stage,model in panels():
        if stage=="e5":
            row=read(reportdir/(model+"-e5.json"));lines.append(f"\n{model} E5 repeat answers matched in {row['matches']}/{len(row['rows'])} recorded repeats.")
    (reportdir/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    return complete

def paired_questions(rows):
    groups=collections.defaultdict(dict);out={}
    for r in rows:
        if r["group"] in ("main_mmlu","short_bbh"):groups[r["dataset"],r["method"]][r["question"]]=r
    for (dataset,m),other in groups.items():
        if m=="cascade":continue
        ref=groups.get((dataset,"cascade"),{});keys=sorted(set(ref)&set(other))
        if not keys:continue
        stats={}
        for metric in ("accuracy","tokens"):
            ds=[ref[k][metric]-other[k][metric] for k in keys if ref[k][metric] is not None and other[k][metric] is not None]
            if not ds:continue
            rng=random.Random(817);b=sorted(statistics.mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
            stats[metric]={"n_pairs":len(ds),"mean_cascade_minus_other":statistics.mean(ds),"paired_question_bootstrap_95":[b[49],b[1949]]}
        out[dataset+"/"+m]=stats
    return out

def pcap_bytes(path):
    import struct
    with path.open("rb") as f:
        head=f.read(24);order={b"\xd4\xc3\xb2\xa1":"<",b"\xa1\xb2\xc3\xd4":">",b"\x4d\x3c\xb2\xa1":"<",b"\xa1\xb2\x3c\x4d":">"}.get(head[:4])
        if not order or len(head)!=24 or struct.unpack(order+"I",head[20:])[0]!=1:raise ValueError("Expected Ethernet pcap")
        total=0
        while h:=f.read(16):
            _,_,inc,_=struct.unpack(order+"IIII",h)
            frame=f.read(inc)
            if len(frame)!=inc:raise ValueError("Truncated capture")
            off=14;kind=int.from_bytes(frame[12:14],"big")
            while kind in (0x8100,0x88a8):kind=int.from_bytes(frame[off+2:off+4],"big");off+=4
            if kind==0x0800:total+=int.from_bytes(frame[off+2:off+4],"big")
            elif kind==0x86dd:total+=40+int.from_bytes(frame[off+4:off+6],"big")
        return total

def archive():
    from datetime import datetime,timezone
    try:
        complete=report()
        label="complete" if complete else "partial"
    except Exception:
        import traceback
        label="needs-review"
        save(OUT/"report/coverage.json",{"complete":False,"verification_error":traceback.format_exc()})
        (OUT/"report/RESULTS.md").write_text("# Evidence verification requires review\n\nThe export contains the evidence available on disk. See coverage.json for the failed check. Earlier generated summaries may predate this export.\n",encoding="utf8")
    dest=ROOT/("AgentRoute_results_"+label+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+".zip")
    inputfiles=read(ROOT/"PACKAGE_SHA256.json")
    members={n:ROOT/n for n in inputfiles}
    members["AgentRoute_A100.ipynb"]=ROOT/"inputs/notebook_source.ipynb"
    members["PACKAGE_SHA256.json"]=ROOT/"PACKAGE_SHA256.json"
    for name in ("runs","models","logs","checkpoints","report","provenance"):
        for p in (OUT/name).rglob("*"):
            if p.is_file() and not p.is_symlink():members["results/"+p.relative_to(OUT).as_posix()]=p
    if (OUT/"peer_identity.json").exists():members["results/peer_identity.json"]=OUT/"peer_identity.json"
    manifest={}
    part=dest.with_suffix(".partial")
    with zipfile.ZipFile(part,"w",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for name,p in sorted(members.items()):
            manifest[name]=sha(p)
            if name in inputfiles and manifest[name]!=inputfiles[name]:raise ValueError("Package source changed "+name)
            z.write(p,name,compress_type=zipfile.ZIP_STORED if name.endswith((".zip",".gz")) else zipfile.ZIP_DEFLATED)
        z.writestr("RESULT_SHA256.json",json.dumps(manifest,sort_keys=True))
    with zipfile.ZipFile(part) as z:
        for name,digest in manifest.items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
            if h.hexdigest()!=digest:raise ValueError("ZIP verification failed "+name)
    part.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(sha(dest)+"  "+dest.name+"\n")
    return dest
