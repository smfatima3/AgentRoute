"""Freeze the storage inventory even when this workspace can no longer allocate compute."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from datetime import datetime,timezone
import modal
from base_images import APP,LOCAL
from submit import write

cohort=sys.argv[1]
plan=json.loads((LOCAL/"PLAN.json").read_bytes())
prior=json.loads((LOCAL/"prior-keys.json").read_bytes())
primary={r["volume"] for r in prior["shards"].values()} if cohort=="a100" else {APP+"-"+k for k in plan["jobs"]}
peers={name+"-peer" for name in primary if any(s in name for s in ("-transport-","-live-","-e4-"))}
def collect(name):
    v=modal.Volume.from_name(name)
    try:
        files=[(e.path,e.size,int(e.mtime)) for e in v.iterdir("/") if e.type.name=="FILE"
               and e.path.split("/",1)[0] in ("runs","provider","models","provenance","peer","checkpoints")]
    except (modal.exception.NotFoundError,FileNotFoundError):files=[]
    return name,files
if __name__=="__main__":
    with ThreadPoolExecutor(8) as pool:volumes=dict(pool.map(collect,sorted(primary|peers)))
    out=LOCAL/"cutoff";out.mkdir(exist_ok=True)
    write(out/("storage-"+cohort+".json"),dict(utc=datetime.now(timezone.utc).isoformat(),cohort=cohort,volumes=volumes))
    groups={}
    for name,files in volumes.items():
        for path,size,_ in files:
            first=path.split("/",1)[0];groups[first]=groups.get(first,0)+size
    print(cohort,"files",sum(map(len,volumes.values())),"GB",{k:round(s/1e9,3) for k,s in groups.items()})

