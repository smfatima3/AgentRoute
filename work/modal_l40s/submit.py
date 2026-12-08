"""Submit every remaining batch exactly once and save each Modal call ID."""
import datetime
import json
import os
from pathlib import Path
import time
import uuid
import modal
from base_images import APP,LOCAL,WORKSPACE
from measurement_limit import admission_folder, digest, execution_plan
def write(path,data):
    tmp=path.with_name(uuid.uuid4().hex+".tmp")
    try:
        tmp.write_text(json.dumps(data,indent=2))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
def main():
    plan_path=execution_plan(LOCAL,reserve=True)
    plan=json.loads(plan_path.read_bytes())
    plan_sha256=digest(plan_path)
    run=admission_folder(LOCAL,plan_path)
    reg=run/"jobs";reg.mkdir(parents=True,exist_ok=True)
    app_id=modal.App.lookup(APP).app_id
    calls={k:modal.Function.from_name(APP,k) for k in ("gpu_job","transport_job")}
    first=["transport-0","transport-1","transport-2","quality-8b","e4-1.7b-1","live-8b-0","live-14b-0","held-8b-core","held-14b-core","e4-14b-1","held-8b-safesieve","held-8b-dense","held-14b-dense","e4-8b-1"]
    labels=[label for label in dict.fromkeys(first+list(plan["jobs"])) if label in plan["jobs"]]
    for label in labels:
        dest=reg/(label+".json")
        if dest.exists():continue
        name="transport_job" if label.startswith("transport-") else "gpu_job"
        call=calls[name].spawn(label,plan_sha256)
        write(dest,dict(label=label,queue=name,call=call.object_id,submitted=time.time(),volume=APP+"-"+label,workspace=WORKSPACE,app_id=app_id))
        print(label,call.object_id,flush=True)
    registry={p.stem:json.loads(p.read_bytes()) for p in reg.glob("*.json")}
    if set(registry)!=set(plan["jobs"]):raise ValueError("Incomplete registry")
    last=max(r["submitted"] for r in registry.values())
    admission=dict(jobs=len(registry),submitted_unix=last,submitted_utc=datetime.datetime.fromtimestamp(last,datetime.timezone.utc).isoformat(),pending_measurements=plan["remaining"],previous=plan["previous"])
    if os.getenv("AR_SAVE_CHECKPOINTS","1") != "0":
        admission["check_after_unix"]=last+1200
    write(run/"admission.json",admission)
    print("Submitted",len(registry),"batches covering",plan["remaining"],"measurements.",flush=True)
if __name__=="__main__":main()

