"""Download committed measurements and verify each referenced raw file."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import uuid

import modal
from base_images import APP, COHORT, LOCAL
from measurement_limit import admission_folder, digest, execution_plan, prior_run_checkpoints, read
from submit import write


def evidence_cohorts(scope):
    previous = [name for name, _, _ in prior_run_checkpoints(LOCAL, scope)]
    names = ["a100", "l40s", *previous, COHORT]
    if len(names) != len(set(names)):
        raise ValueError("The current run's evidence directory would overwrite an earlier run")
    return names


def assignments(cohort):
    limit=read(LOCAL/"MEASUREMENT_LIMIT.json")
    if cohort=="a100":
        return {label:(s["volume"],s["model"],s["stages"],{}) for label,s in
                read(LOCAL/limit["prior_keys"])["shards"].items()}
    if cohort=="l40s":
        snapshot=read(LOCAL/limit["cutoff_keys"])
        prefix="agentroute-l40s-dec02"
    else:
        scope = execution_plan(LOCAL)
        if cohort == COHORT:
            registry = admission_folder(LOCAL, scope)
            snapshot = read(registry / "progress.json")
            prefix = APP
        else:
            for name, registry, snapshot_path in prior_run_checkpoints(LOCAL, scope):
                if name == cohort:
                    return {label:(read(registry/"jobs"/(label+".json"))["volume"], s["model"],
                                   s["accepted"], s["reference"])
                            for label,s in read(snapshot_path)["shards"].items()
                            if any(s["accepted"].values()) or any(s["reference"].values())}
            raise ValueError("Unknown evidence cohort: "+cohort)
    return {label:(prefix+"-"+label,s["model"],s["accepted"],s["reference"])
            for label,s in snapshot["shards"].items()}


def safe_path(root,relative):
    p=PurePosixPath(relative)
    if p.is_absolute() or ".." in p.parts or "\\" in relative or ":" in relative:
        raise ValueError("Invalid path in evidence receipt")
    path = root.joinpath(*p.parts)
    if os.name == "nt":
        absolute = os.path.abspath(path)
        if not absolute.startswith("\\\\?\\"):
            absolute = "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
        return Path(absolute)
    return path


def copy_file(volume,key,dest,expected=None):
    if dest.is_file():
        if expected and (dest.stat().st_size!=expected["bytes"] or digest(dest)!=expected["sha256"]):
            raise ValueError("Existing file differs from the committed digest")
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        tmp=dest.with_name("."+uuid.uuid4().hex+".part")
        try:
            h=hashlib.sha256()
            with tmp.open("xb") as f:
                for block in volume.read_file(key):
                    f.write(block);h.update(block)
            if expected and (tmp.stat().st_size!=expected["bytes"] or h.hexdigest()!=expected["sha256"]):
                raise ValueError("Downloaded file differs from the committed digest")
            os.replace(tmp,dest)
            return
        except (ValueError,FileNotFoundError):
            raise
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)
        finally:
            tmp.unlink(missing_ok=True)


def export(item):
    volume,root,model,stage,key,reference=item
    rel=f"runs/{model}/{stage}/accepted/{key}.json"
    path=safe_path(root,rel)
    copy_file(volume,rel,path)
    receipt=read(path)
    if (receipt["stage"],receipt["model"],receipt["key"])!=(stage,model,key) or not receipt["files"]:
        raise ValueError("Receipt identity or file list invalid")
    for item in receipt["files"]:
        dest=safe_path(root,item["path"])
        if not item["path"].startswith(f"runs/{model}/{stage}/"):
            raise ValueError("Raw record belongs to another panel")
        copy_file(volume,item["path"],dest,item)
    return stage,reference


def main(cohort,workers):
    tasks=[]
    for label,(name,model,primary,refs) in assignments(cohort).items():
        volume=modal.Volume.from_name(name)
        root=LOCAL/"evidence"/cohort/label
        for is_ref,stages in ((False,primary),(True,refs)):
            for stage,keys in stages.items():
                tasks.extend((volume,root,model,stage,key,is_ref) for key in keys)
    totals={};errors=[];references=0
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures={pool.submit(export,t):t for t in tasks}
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            try:
                stage,ref=future.result()
                if ref:references+=1
                else:totals[stage]=totals.get(stage,0)+1
            except Exception as exc:
                _,root,model,stage,key,_=futures[future]
                errors.append(dict(shard=root.name,model=model,stage=stage,key=key,error=type(exc).__name__))
            if i%300==0:print(cohort,i,"/",len(tasks),"errors",len(errors),flush=True)
    report=dict(cohort=cohort,verified=totals,reference_only=references,errors=errors,utc=time.time())
    out=LOCAL/"evidence"/cohort;out.mkdir(parents=True,exist_ok=True)
    write(out/"export.json",report)
    print(cohort,totals,"reference-only",references,"errors",len(errors),flush=True)
    if errors:raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort")
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    main(args.cohort,args.workers)
