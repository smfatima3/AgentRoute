import json
from pathlib import Path
import sys
import time
import modal

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"work/agentroute_modal_codex"))
from modal_agentroute import remote
folder=root/"outputs/qwen3_1_7b_smoke/runs/20261027T083720-ad357b11"
state=json.loads((folder/"session.json").read_text())
record={"operation_id":state["plan"]["operation_id"], "gpu_terminated":False, "cpu_terminated":False, "downloaded":[], "errors":[]}

def save():
    (folder/"recovery.json").write_text(json.dumps(record,indent=2)+"\n")

def attempt(label,fn):
    for i in range(3):
        try:
            value=fn()
            print(label+": succeeded",flush=True)
            return True,value
        except Exception as exc:
            record["errors"].append({"action":label,"attempt":i+1,"error_type":type(exc).__name__,"message":str(exc)})
            save()
            print(label+": "+type(exc).__name__,flush=True)
            if i<2:time.sleep(2)
    return False,None

save()
okay,gpu=attempt("Reconnect GPU",lambda:modal.Sandbox.from_id(state["gpu_sandbox"]))
if okay:
    try:
        for filename in ["serving_preflight.json","server.log"]:
            success,_=attempt("Download "+filename,lambda filename=filename:gpu.filesystem.copy_to_local("/gpu-logs/"+state["plan"]["operation_id"]+"/"+filename,folder/filename))
            if success:record["downloaded"].append(filename)
    finally:
        record["gpu_terminated"],_=attempt("Terminate recorded GPU",lambda:gpu.terminate(wait=True))
        save()
okay,cpu=attempt("Reconnect CPU",lambda:modal.Sandbox.from_id(state["cpu_sandbox"]))
if okay:
    try:
        for filename in ["serving_preflight.json","server.log"]:
            if (folder/filename).exists():
                attempt("Preserve "+filename+" in project",lambda filename=filename:cpu.filesystem.copy_from_local(folder/filename,"/work/project/logs/"+state["plan"]["operation_id"]+"-"+filename))
        success,_=attempt("Export saved project",lambda:remote(cpu,"export",300))
        if success:
            success,_=attempt("Download measured results",lambda:cpu.filesystem.copy_to_local("/work/latest_export.zip",folder/"AgentRoute_results.zip"))
            if success:record["downloaded"].append("AgentRoute_results.zip")
    finally:
        record["cpu_terminated"],_=attempt("Terminate recorded CPU",lambda:cpu.terminate(wait=True))
        save()
record["status"]="recovered" if record["gpu_terminated"] and record["cpu_terminated"] and "AgentRoute_results.zip" in record["downloaded"] else "needs_attention"
save()
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(0 if record["status"]=="recovered" else 1)
