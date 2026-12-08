"""Export accepted E3 and E5 data, verifying the identity, bytes and digest of each record."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time
import uuid
import modal
from base_images import LOCAL
from submit import write

COHORT=sys.argv[1]
PREFIX={"a100":"agentroute-paper-a100-dec01","l40s":"agentroute-l40s-dec02"}[COHORT]
MODELS=sys.argv[2:] or ["8B","14B"]
def get(v,key):
    for attempt in range(4):
        try:return b"".join(v.read_file(key))
        except (modal.exception.NotFoundError,FileNotFoundError):raise
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
def save(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(uuid.uuid4().hex+".tmp")
    tmp.write_bytes(b)
    tmp.replace(path)
def sync(task):
    vol, receipt_path, model, stage, key = task
    root=LOCAL/"evidence"/COHORT/("quality-"+model.lower())
    path=root/receipt_path
    data=path.read_bytes() if path.is_file() else get(vol,receipt_path)
    rec=json.loads(data)
    if (rec["stage"],rec["model"],rec["key"])!=(stage,model,key) or not rec["files"]:
        raise ValueError("Unexpected receipt")
    for item in rec["files"]:
        rel=Path(item["path"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:3]!=("runs",model,stage):
            raise ValueError("Unexpected path in quality receipt")
        cached=root/rel
        b=cached.read_bytes() if cached.is_file() else get(vol,rel.as_posix())
        if len(b)!=item["bytes"] or sha256(b).hexdigest()!=item["sha256"]:
            raise ValueError("Raw content does not match receipt")
        if not cached.exists(): save(cached,b)
    if not path.exists():save(path,data)
    return model+"/"+stage
def main():
    tasks=[]
    for model in MODELS:
        v=modal.Volume.from_name(PREFIX+"-quality-"+model.lower())
        for stage in ("e3","e5"):
            base=f"runs/{model}/{stage}/accepted/"
            try:paths=[e.path for e in v.iterdir(base) if e.path.startswith(base) and e.path.endswith(".json")]
            except (modal.exception.NotFoundError,FileNotFoundError):paths=[]
            tasks.extend((v,p,model,stage,p[len(base):-5]) for p in paths)
    print("Exporting",len(tasks),"quality receipts and raw records from",COHORT,flush=True)
    errors=[];counts={}
    with ThreadPoolExecutor(10) as pool:
        futures={pool.submit(sync,t):t[1] for t in tasks}
        for i,future in enumerate(as_completed(futures),1):
            try:
                panel=future.result();counts[panel]=counts.get(panel,0)+1
            except Exception as err:
                errors.append({"receipt":futures[future],"error":type(err).__name__})
            if i%200==0:print("checked",i,"errors",len(errors),flush=True)
    report={"cohort":COHORT,"planned_export":len(tasks),"verified":counts,"errors":errors}
    write(LOCAL/("export-quality-"+COHORT+"-"+"-".join(MODELS)+".json"),report)
    print(counts,"errors",len(errors),flush=True)
    if errors:raise SystemExit(1)
if __name__=="__main__":
    main()

