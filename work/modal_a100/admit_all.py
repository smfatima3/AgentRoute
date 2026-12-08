"""Persist the provider invocation for every disjoint shard and never duplicate a live call."""
import concurrent.futures
import json
from pathlib import Path
import sys
import time
import modal
root=Path(__file__).resolve().parents[2]/"outputs/agentroute_modal_a100"/"admission"
root.mkdir(parents=True,exist_ok=True)
fn=modal.Function.from_name("agentroute-a100-admission-dec01","supervise")
keys=["quality-8b","quality-14b","heldout-8b-0","heldout-14b-0"]+[f"transport-shared-{i}" for i in range(3)]+[f"{s}-{m}-{i}" for i in range(3) for s,ms in (("e4",("1.7b","8b","14b")),("live",("8b","14b"))) for m in ms]
def submit(k):
    p=root/(k+".json")
    if p.exists():
        d=json.loads(p.read_bytes())
        if "--recover-failed" not in sys.argv:return
        try:modal.FunctionCall.from_id(d["call"]).get(timeout=0)
        except (modal.exception.OutputExpiredError,modal.exception.ConnectionError):raise
        except TimeoutError:return
        except Exception:
            p.rename(root/(k+"-prior-"+d["call"]+".json"))
        else:return
    c=fn.spawn(k)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(dict(label=k,call=c.object_id,submitted=time.time(),workspace="shahmuhammadali590"),indent=2));tmp.replace(p)
    print(k,c.object_id,flush=True)
if __name__=="__main__":
    selected=[k for k in keys if k in sys.argv] or keys
    with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(submit,selected))

