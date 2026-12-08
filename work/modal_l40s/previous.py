"""Freeze an index of prior committed keys directly from the stopped A100 volumes."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import modal

ROOT=Path(__file__).resolve().parents[2]
BUNDLE=ROOT/"outputs/agentroute_a100/AgentRoute_A100"
LOCAL=ROOT/"outputs/agentroute_l40s"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0,str(BUNDLE/"runner"))
from common import plan,read,save
PREFIX="agentroute-paper-a100-dec01"
history=read(ROOT/"outputs/agentroute_modal_a100/ledger-progress.json")
def recover(item):
    label,counts=item
    volume=modal.Volume.from_name(PREFIX+"-"+label)
    parts=label.split("-");model=parts[1] if parts[1]=="shared" else parts[1].upper()
    stages={}
    for stage,n in counts.items():
        base=f"runs/{model}/{stage}/accepted/"
        try:keys=sorted(p.path[len(base):-5] for p in volume.iterdir(base) if p.path.startswith(base) and p.path.endswith(".json"))
        except (modal.exception.NotFoundError,FileNotFoundError):keys=[]
        if len(keys)!=n or not set(keys).issubset(plan(stage,model)):raise ValueError((label,stage,n,len(keys)))
        stages[stage]=keys
    return label,dict(volume=PREFIX+"-"+label,model=model,stages=stages)
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(10) as pool:shards=dict(pool.map(recover,history["shards"].items()))
    total=sum(len(keys) for shard in shards.values() for keys in shard["stages"].values())
    assert total==history["accepted"]==1838
    save(LOCAL/"prior-keys.json",dict(workspace="shahmuhammadali590",cohort="A100-80GB / prior CPU transport",accepted=total,shards=shards))
    print(total,"prior receipt keys verified against the frozen plans.",flush=True)

