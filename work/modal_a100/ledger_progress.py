"""Count committed experiment keys independently of worker liveness or provider checkpoints."""
import concurrent.futures
import datetime
import json
from pathlib import Path
import modal
from status import NAME,inventory,registry,record
labels=["quality-8b","quality-14b","heldout-8b-0","heldout-14b-0"]+[f"transport-shared-{i}" for i in range(3)]+[f"{s}-{m}-{i}" for i in range(3) for s,ms in (("e4",("1.7b","8b","14b")),("live",("8b","14b"))) for m in ms]
def count(label):
    stage,m,*_=label.split("-")
    model=m if m=="shared" else m.upper()
    vol=modal.Volume.from_name(NAME+"-"+label)
    stages=["e3","e5"] if stage=="quality" else [stage]
    counts={}
    for s in stages:
        try:counts[s]=sum(e.path.endswith(".json") for e in vol.iterdir(f"/runs/{model}/{s}/accepted"))
        except (FileNotFoundError,modal.exception.NotFoundError):counts[s]=0
    return label,counts
def main():
    rows=inventory()
    byname={}
    for r in sorted(rows,key=lambda r:r["created"]):byname[r["name"]]=r
    with concurrent.futures.ThreadPoolExecutor(10) as pool:measurements=dict(pool.map(count,labels))
    totals={}
    for values in measurements.values():
        for key,n in values.items():totals[key]=totals.get(key,0)+n
    state=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),accepted=sum(totals.values()),expected=5930,totals=totals,shards=measurements,active=[dict(name=r["name"],gpu=r["gpu"],id=r["id"]) for r in byname.values() if r["started"] and not r["finished"]],queued=[r["name"] for r in byname.values() if not r["started"] and not r["finished"] and r["provider_status"]=="GENERIC_STATUS_UNSPECIFIED"])
    record(registry/"ledger-progress.json",state)
    print(json.dumps({k:v for k,v in state.items() if k not in ("shards","active","queued")}),flush=True)
    print("Allocated by type",[(r["name"].replace(NAME+"-",""),r["gpu"]) for r in state["active"]],flush=True)
    print("Queued",len(state["queued"]),flush=True)
if __name__=="__main__":main()

