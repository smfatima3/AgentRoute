import argparse
import json
from pathlib import Path
import time
import modal

parser=argparse.ArgumentParser()
parser.add_argument("--base",required=True)
parser.add_argument("--expected",type=int,default=50)
args=parser.parse_args()
base=Path(args.base).resolve()
folders=sorted((base/"runs").glob("*/session.json"))
if not folders:raise SystemExit("No run record found")
path=folders[-1];folder=path.parent
state=json.loads(path.read_text())
plan=state["plan"]
assert plan["model_key"]=="1.7b" and plan["stage"]=="smoke" and plan["limit"]==args.expected
operation=plan["operation_id"]
record={"operation_id":operation,"source":"Persistent Modal volumes","sandboxes":{},"files":[],"errors":[]}
def save():
    (folder/"volume_recovery.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
work=modal.Volume.from_name(plan["volume_name"])
execute_path="operations/"+operation+"-execute.json"
for trial in range(18):
    try:
        execution=json.loads(b"".join(work.read_file(execute_path)))
        if execution.get("status") in ["passed","failed"]:break
    except FileNotFoundError:pass
    print("Waiting for the completed operation record to reach persistent storage",flush=True)
    time.sleep(5)
else:raise SystemExit("Operation has not completed in the persisted record; no sandbox stopped")
record["execution_status"]=execution["status"]
save()
for kind in ["gpu_sandbox","cpu_sandbox"]:
    if not state.get(kind):continue
    try:
        sb=modal.Sandbox.from_id(state[kind])
        sb.terminate(wait=True)
        code=sb.poll()
        record["sandboxes"][kind]={"id":state[kind],"terminated":code is not None,"exit_code":code}
        print(kind+" stopped; status "+str(code),flush=True)
    except Exception as exc:
        record["errors"].append({"action":"stop "+kind,"type":type(exc).__name__,"message":str(exc)})
        print(kind+": "+type(exc).__name__,flush=True)
    save()
logs=modal.Volume.from_name(plan["volume_name"]+"-gpu-logs")
def fetch(volume,remote,local):
    try:
        data=b"".join(volume.read_file(remote))
        local=local.resolve()
        if not local.is_relative_to(base):raise RuntimeError("Output path escaped run directory")
        local.parent.mkdir(parents=True,exist_ok=True)
        local.write_bytes(data)
        record["files"].append({"volume_path":remote,"local":str(local),"bytes":len(data)})
        print("Downloaded "+remote+" ("+str(len(data))+" bytes)",flush=True)
    except Exception as exc:
        record["errors"].append({"action":"read "+remote,"type":type(exc).__name__,"message":str(exc)})
        print("Read "+remote+": "+type(exc).__name__,flush=True)
    save()
for name in ["serving_preflight.json","server.log"]:
    fetch(logs,operation+"/"+name,folder/name)
for name in ["deployment.json","prepared.json","operations/"+operation+"-prepare.json",execute_path]:
    fetch(work,name,folder/"retrieved/deployment"/name)
for remote in ["project/setup/generation_check.json","project/data/manifest.json","project/configs/study.json"]:
    fetch(work,remote,folder/"retrieved"/remote)
for entry in work.iterdir("project/setup/smoke_results/"+operation,recursive=True):
    if entry.path.endswith(".json"):
        remote=entry.path.lstrip("/")
        fetch(work,remote,folder/"retrieved"/remote)
rows=[]
for p in (folder/"retrieved/project/setup/smoke_results").rglob("*.json"):
    item=json.loads(p.read_text(encoding="utf-8"))
    if "id" in item and "quality" in item:rows.append(item)
record["attempts_retrieved"]=len(rows)
record["status"]="recovered" if len(rows)==args.expected and not record["errors"] and all(record["sandboxes"].get(k,{}).get("terminated") for k in ["gpu_sandbox","cpu_sandbox"]) else "needs_attention"
save()
print("Recovery status: "+record["status"]+"; attempts="+str(len(rows)),flush=True)
raise SystemExit(0 if record["status"]=="recovered" else 1)
