"""Re-extract the blinded numeric observations from the original local recovery workspace."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

DEST=Path(__file__).resolve().parents[1]/"evidence"
def frames(p):
    counts=Counter()
    with p.open("rb") as f:
        header=f.read(24)
        order={bytes.fromhex(x):o for x,o in (("d4c3b2a1","<"),("a1b2c3d4",">"),("4d3cb2a1","<"),("a1b23c4d",">"))}[header[:4]]
        assert struct.unpack(order+"I",header[20:])[0]==1
        while chunk:=f.read(16):
            length=struct.unpack(order+"IIII",chunk)[2]
            b=f.read(length);assert len(b)==length
            k=int.from_bytes(b[12:14],"big");i=14
            while k in (0x8100,0x88a8):
                k=int.from_bytes(b[i+2:i+4],"big");i+=4
            if k==0x800:counts[int.from_bytes(b[i+2:i+4],"big")]+=1
            if k==0x86dd:counts[40+int.from_bytes(b[i+4:i+6],"big")]+=1
    return counts

def export(workspace):
    sys.path.insert(0,str(workspace/"work/modal_l40s"))
    import paper_analysis as p
    from export_evidence import evidence_cohorts,assignments,safe_path
    from agentroute.evaluation import score_text
    scope=p.execution_plan(p.LOCAL)
    gold={ds:{x["id"]:x for line in (p.BUNDLE/"inputs"/ds/"test.jsonl").read_bytes().splitlines()
              for x in [json.loads(line)]} for ds in ("bbh","mmlu")}
    with gzip.open(DEST/"observations.jsonl.gz","wt",encoding="utf8",compresslevel=5) as out:
        for cohort in evidence_cohorts(scope):
            for shard,(_,model,stages,_) in assignments(cohort).items():
                base=p.LOCAL/"evidence"/cohort/shard
                for panel,keys in stages.items():
                    for key in keys:
                        if panel=="e3":continue
                        receipt=p.read(safe_path(base,f"runs/{model}/{panel}/accepted/{key}.json"))
                        f=receipt["files"][0];rawpath=safe_path(base,f["path"])
                        raw=rawpath.read_bytes();assert hashlib.sha256(raw).hexdigest()==f["sha256"]
                        r=json.loads(raw);v=dict(panel=panel,key=key,model=model,cohort=cohort,shard=shard,original_sha256=f["sha256"])
                        if panel=="heldout":
                            t=r["task"];reference=gold[t["dataset"]][t["question_id"]]
                            assert score_text(r["final_text"],reference)["quality"]==r["quality"]
                            v.update(task=t,status=r["status"],quality=r["quality"],tokens=r["total_online_tokens"],
                                     usage_complete=r["usage_complete"],prediction=r["prediction"],final_text=r["final_text"],
                                     reference={k:reference[k] for k in reference if k in ("metric","answer","answers","id")})
                        elif panel in ("live","e4"):
                            v.update(method=r["method"],rep=r["rep"],condition=[r["mode"],r["n"],r["rate"],r["scenario"]],events=[])
                            for e in r["events"]:
                                ev={k:e[k] for k in ("scheduled","finish","correct","dropped") if k in e}
                                ev["error"]="error" in e
                                if "finish" in e:
                                    ev["body"]=sum(2*d["bytes_each_way"] for rt in e["routes"] for d in rt["deliveries"])
                                    ev["tokens"]=sum(w["tokens"]["prompt_tokens"]+w["tokens"]["completion_tokens"] for w in e["initial"]+e["latest"])
                                v["events"].append(ev)
                        elif panel=="transport":
                            cap=receipt["files"][1];file=safe_path(base,cap["path"])
                            with file.open("rb") as stream: assert hashlib.file_digest(stream,"sha256").hexdigest()==cap["sha256"]
                            v.update(capture=cap["sha256"],ip_length_counts=frames(file),metrics=r)
                        elif panel=="e5":
                            v.update(reference_sha256=receipt["reference_sha256"],match=receipt["match"],
                                     selected_answer=r["vote"]["selected_answer"],correct=r["correct"])
                        else:raise AssertionError(panel)
                        out.write(json.dumps(v,separators=(",",":"))+"\n")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("workspace",type=Path);export(ap.parse_args().workspace.resolve())
