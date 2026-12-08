"""Independently score E3 and reproduce E5 joins using the original cohort reference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from base_images import BUNDLE, LOCAL
from submit import write
sys.path.insert(0,str(BUNDLE/"runner"))
from common import plan, sha
from report import independent_score
from quality_statistics import analyze

def read(p):
    return json.loads(p.read_bytes())

def records(cohort,model,stage):
    root=LOCAL/"evidence"/cohort/("quality-"+model.lower())
    folder=root/"runs"/model/stage/"accepted"
    for receipt in folder.glob("*.json"):
        rec=read(receipt)
        if (rec["stage"],rec["model"],rec["key"])!=(stage,model,receipt.stem):
            raise ValueError("Receipt identity mismatch")
        if len(rec["files"])!=1:raise ValueError("Unexpected quality evidence set")
        item=rec["files"][0];f=root/item["path"]
        if sha(f)!=item["sha256"] or f.stat().st_size!=item["bytes"]:
            raise ValueError("Quality evidence digest mismatch")
        yield receipt.stem,(rec,f)

def run(model):
    spec=read(LOCAL/"PLAN.json")["jobs"].get("quality-"+model.lower(),{})
    refs=set(spec.get("reference_only",{}).get("e3",[]))
    allrows={};same_cohort={};e5=[];counts=Counter()
    for cohort in ("a100","l40s"):
        for key,(rec,raw) in records(cohort,model,"e3"):
            if not independent_score(read(raw)):raise ValueError("Independent answer disagreement in "+key)
            same_cohort[cohort,key]=(rec,raw)
            if cohort=="l40s" and key in refs:continue
            if key in allrows:raise ValueError("Duplicate primary inference "+key)
            allrows[key]=(cohort,raw);counts[cohort]+=1
        for key,(rec,raw) in records(cohort,model,"e5"):
            ref,source=same_cohort[cohort,key]
            if rec["reference_sha256"]!=ref["files"][0]["sha256"]:
                raise ValueError("Independent reference digest mismatch")
            a,b=read(source),read(raw)
            match=a["vote"]["selected_answer"]==b["vote"]["selected_answer"]
            if rec["match"]!=match or not independent_score(b):
                raise ValueError("E5 verification disagreed")
            e5.append(dict(key=key,cohort=cohort,match=match,reference=rec["reference_sha256"],repeat=rec["files"][0]["sha256"]))
    if set(allrows)!=set(plan("e3",model)) or len(e5)!=12 or {r["key"] for r in e5}!=set(plan("e5",model)):
        raise ValueError("Incomplete primary quality matrix for "+model)
    if set(k for c,k in same_cohort if c=="l40s" and k in refs)!=refs:
        raise ValueError("Missing same-hardware reference")
    with TemporaryDirectory(dir=LOCAL) as tmp:
        base=Path(tmp);folder=base/"shard0";folder.mkdir()
        for key,(cohort,file) in allrows.items():
            dst=folder/(key+".json")
            try:os.link(file,dst)
            except OSError:shutil.copyfile(file,dst)
        stats=analyze(base)
    pairs={}
    for method in stats:
        if method=="cascade":continue
        by=Counter()
        for q in range(48):
            for s in (17,29,43):
                left=allrows[f"{q}-{s}-cascade"][0]; right=allrows[f"{q}-{s}-{method}"][0]
                by[left+"/"+right]+=1
        pairs[method]=dict(by)
    report=dict(model=model,utc=datetime.now(timezone.utc).isoformat(),independently_scored_e3=len(allrows),cohorts=dict(counts),
                reference_only=len(refs),repeat_answer_matches=sum(r["match"] for r in e5),repeats=e5,
                e3_statistics=stats,hardware_of_matched_pairs=pairs,
                inference_scope="48 private-clue questions with three seeds per question. Eight-billion parameter primary rows span A100 and L40S. Timing and receiver measurements are outside this analysis.")
    target=LOCAL/"cutoff"/(model+"-quality-audit.json");write(target,report)
    print(model,len(allrows),"independent E3 scores;",report["repeat_answer_matches"],"/12 repeat answers matched",dict(counts),flush=True)
if __name__=="__main__":
    for model in sys.argv[1:] or ("8B","14B"):run(model)

