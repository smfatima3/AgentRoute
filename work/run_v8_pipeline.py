import json
import os
from pathlib import Path
import sys
import threading
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT/"work/updated_v8/agentroute_modal_codex"
OUT=ROOT/"outputs/qwen3_1_7b_v8_comparison"
CONTROL=ROOT/"work/v8_compare_control.json"
sys.path.insert(0,str(PROJECT))
import modal
import modal_agentroute as launcher
from modal_runner.plan import make_plan

RESUME_SMOKE="--resume-after-smoke" in sys.argv
if RESUME_SMOKE:
    state=json.loads((OUT/"pipeline_state.json").read_text(encoding="utf-8"))
    if "compare" in state["stages"]:
        raise RuntimeError("Comparison already has a session; inspect it before resuming")
    state["controller_pid"]=os.getpid()
else:
    state={"controller_pid":os.getpid(),"model":"1.7b","campaign":"v8","stages":{}}
def save():
    (OUT/"pipeline_state.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")

def monitor(stop_event):
    volume=modal.Volume.from_name("agentroute-codex-1-7b-v8")
    previous=None;job_methods={}
    while not stop_event.wait(30):
        snapshot={"fitting":{},"development":{}}
        try:
            entries=list(volume.iterdir("project/checkpoints/Qwen3-1.7B/mmlu",recursive=True))
            for method in ["safesieve","card","agentnet"]:
                names=[e.path.rsplit("/",1)[-1] for e in entries if ("/"+method+"/") in e.path]
                snapshot["fitting"][method]={"train_attempts":sum(n.startswith("train_") and n.endswith(".json") for n in names),"iterations":sum(n.startswith("iteration_") for n in names),"checkpoint":any(n in ["checkpoint.pt","checkpoint.pkl"] for n in names)}
        except Exception as exc:
            snapshot["fitting_status"]=type(exc).__name__
        try:
            entries=list(volume.iterdir("project/results",recursive=True))
            for entry in entries:
                if entry.path.endswith("/job.json") and entry.path not in job_methods:
                    job=json.loads(b"".join(volume.read_file(entry.path)))
                    job_methods[entry.path]=job["method"]
            for path,method in job_methods.items():
                parent=path.rsplit("/",1)[0]+"/"
                snapshot["development"][method]=sum(e.path.startswith(parent) and e.path.endswith(".json") and not e.path.endswith("/job.json") for e in entries)
        except Exception as exc:
            snapshot["development_status"]=type(exc).__name__
        if snapshot!=previous:
            print("PROGRESS "+json.dumps(snapshot),flush=True)
            (OUT/"live_progress.json").write_text(json.dumps(snapshot,indent=2)+"\n",encoding="utf-8")
            previous=snapshot

def run_stage(stage,hours):
    plan=make_plan("1.7b",stage,hours=hours,campaign="v8")
    state["stages"][stage]={"status":"starting","plan":plan};save()
    before=set((OUT/"runs").glob("*/session.json"))
    event=threading.Event()
    if stage=="compare":
        threading.Thread(target=monitor,args=(event,),daemon=True).start()
    error=None
    try:
        launcher.run_cloud(plan,OUT/"runs")
    except Exception as exc:
        error=exc
    finally:event.set()
    paths=set((OUT/"runs").glob("*/session.json"))-before
    if len(paths)!=1:raise RuntimeError("Expected one new session record")
    path=paths.pop();record=json.loads(path.read_text(encoding="utf-8"))
    state["stages"][stage].update(session=str(path),status=record["status"],operation_id=record["plan"]["operation_id"]);save()
    if error:
        if record.get("experiment_status")=="passed" and record.get("export_status")=="pending_recovery":
            if any("termination" in item.lower() for item in record.get("cleanup_errors",[])):launcher.stop(path)
            launcher.recover(path)
            record=json.loads(path.read_text(encoding="utf-8"))
        else:raise error
    if record.get("export_status")!="verified":raise RuntimeError("Export is not verified")
    state["stages"][stage]["status"]="verified";save()
    return path,record

print("Controller PID:",os.getpid(),flush=True)
if launcher.doctor():raise SystemExit(2)
if RESUME_SMOKE:
    path=Path(state["stages"]["smoke"]["session"])
    record=json.loads(path.read_text(encoding="utf-8"))
    if record.get("experiment_status")!="passed" or record.get("export_status")!="verified" or record.get("cleanup_errors"):
        raise RuntimeError("Prior smoke must be passed, verified and cleaned up")
else:
    path,record=run_stage("smoke",2)
rows=[]
with zipfile.ZipFile(path.parent/"AgentRoute_results.zip") as archive:
    prefix="project/setup/smoke_results/"+record["plan"]["operation_id"]+"/"
    for name in archive.namelist():
        if name.startswith(prefix) and name.endswith(".json"):
            row=json.loads(archive.read(name))
            if "id" in row and "quality" in row:rows.append(row)
review={"operation_id":record["plan"]["operation_id"],"attempts":len(rows),"correct":sum(r["quality"] for r in rows),"rows":[{k:r.get(k) for k in ["id","status","quality","format_ok","final_text","llm_calls","total_online_tokens"]} for r in rows]}
(OUT/"smoke_review.json").write_text(json.dumps(review,indent=2)+"\n",encoding="utf-8")
print("SMOKE_REVIEW "+json.dumps(review),flush=True)
if len(rows)!=2 or not all(r["status"]=="ok" and r["format_ok"] for r in rows):raise RuntimeError("Smoke output gate failed")
state["status"]="awaiting_local_smoke_review";save()
print("Smoke verified. Awaiting the local review marker before the authorized comparison.",flush=True)
for _ in range(1800):
    if CONTROL.exists():
        marker=json.loads(CONTROL.read_text(encoding="utf-8"))
        if marker.get("smoke_operation_id")==record["plan"]["operation_id"] and marker.get("action")=="continue_compare":break
    time.sleep(1)
else:raise SystemExit("Local review marker not supplied within 30 minutes")
state["status"]="comparing";save()
path,record=run_stage("compare",4)
state["status"]="complete";save()
print("PIPELINE_COMPLETE "+str(path.parent/"AgentRoute_results.zip"),flush=True)
