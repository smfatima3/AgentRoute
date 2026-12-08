import json
from pathlib import Path
import modal

root=Path(__file__).resolve().parents[1]
folder=root/"outputs/qwen3_1_7b_smoke/runs/20261027T083720-ad357b11"
state=json.loads((folder/"session.json").read_text())
record={"operation_id":state["plan"]["operation_id"],"source":"Persistent Modal volumes after sandbox shutdown","sandboxes":{},"files":[],"errors":[]}
def save():
    (folder/"volume_recovery.json").write_text(json.dumps(record,indent=2)+"\n")
for kind in ["gpu_sandbox","cpu_sandbox"]:
    try:
        sb=modal.Sandbox.from_id(state[kind])
        sb.terminate(wait=True)
        code=sb.poll()
        record["sandboxes"][kind]={"id":state[kind],"terminated":code is not None,"exit_code":code}
        print(kind+" terminated; exit status "+str(code),flush=True)
    except Exception as exc:
        record["errors"].append({"action":"terminate "+kind,"type":type(exc).__name__,"message":str(exc)})
        print(kind+": "+type(exc).__name__,flush=True)
    save()
work=modal.Volume.from_name(state["plan"]["volume_name"])
logs=modal.Volume.from_name(state["plan"]["volume_name"]+"-gpu-logs")

def fetch(volume,remote,local):
    try:
        data=b"".join(volume.read_file(remote))
        local.parent.mkdir(parents=True,exist_ok=True)
        local.write_bytes(data)
        record["files"].append({"volume_path":remote,"local":str(local),"bytes":len(data)})
        print("Downloaded "+remote+" ("+str(len(data))+" bytes)",flush=True)
    except Exception as exc:
        record["errors"].append({"action":"read "+remote,"type":type(exc).__name__,"message":str(exc)})
        print("Read "+remote+": "+type(exc).__name__,flush=True)
    save()
for filename in ["serving_preflight.json","server.log"]:
    fetch(logs,state["plan"]["operation_id"]+"/"+filename,folder/filename)
for filename in ["deployment.json","prepared.json","operations/"+state["plan"]["operation_id"]+"-prepare.json","operations/"+state["plan"]["operation_id"]+"-execute.json"]:
    fetch(work,filename,folder/"retrieved"/"deployment"/filename)
for remote in ["project/setup/generation_check.json","project/data/manifest.json","project/configs/study.json"]:
    fetch(work,remote,folder/"retrieved"/remote)
for entry in work.iterdir("project/setup/smoke_results/"+state["plan"]["operation_id"],recursive=True):
    if entry.path.endswith(".json"):
        fetch(work,entry.path,folder/"retrieved"/entry.path)
record["status"]="recovered" if all(record["sandboxes"].get(k,{}).get("terminated") for k in ["gpu_sandbox","cpu_sandbox"]) and not record["errors"] else "needs_attention"
save()
print("Volume recovery status: "+record["status"],flush=True)
