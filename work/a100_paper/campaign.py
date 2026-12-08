import argparse
import contextlib
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from common import DATA,MODELS,OUT,ROOT,STAGES,STUDY,attempt,done,panels,plan,read,save,sha,tally

def stamp():return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
@contextlib.contextmanager
def lock():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"controller.lock").open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("A campaign or final export is already active in this results directory.")
        yield
def snapshot():
    summary=tally()
    row={"utc":stamp(),"progress":{k:[s["accepted"],s["expected"]] for k,s in summary.items()}}
    save(OUT/"checkpoints"/(row["utc"]+".json"),row)
    save(OUT/"checkpoints/LATEST.json",row)
    backup=os.environ.get("AGENTROUTE_BACKUP","").strip()
    if backup:
        dest=Path(backup).expanduser().resolve()
        if dest==OUT or OUT in dest.parents or dest in OUT.parents:raise ValueError("Backup and results directories must be separate.")
        for section in ("runs","logs","models","checkpoints","report","provenance","peer_identity.json"):
            top=OUT/section
            paths=top.rglob("*") if top.is_dir() else [top]
            for src in paths:
                if not src.is_file() or src.is_symlink() or src.name.endswith(".tmp"):continue
                target=dest/src.relative_to(OUT)
                if target.is_file() and (target.stat().st_size,target.stat().st_mtime_ns)==(src.stat().st_size,src.stat().st_mtime_ns):continue
                target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_name(target.name+".copying")
                shutil.copy2(src,tmp);tmp.replace(target)
    return row
def setup(which):
    env=ROOT/".envs"/which
    if not (env/"bin/python").exists():subprocess.run([sys.executable,"-m","venv",str(env)],check=True)
    py=env/"bin/python"
    if which=="gpu":
        args=["vllm==0.8.5","transformers==4.51.3","numpy==2.2.6","huggingface-hub==0.30.2","requests>=2.32,<3"]
    elif which=="client":args=["-r",str(DATA/"client.lock")]
    else:raise ValueError(which)
    subprocess.run([py,"-m","pip","install",*args],check=True)
    subprocess.run([py,"-m","pip","check"],check=True)
    prov=OUT/"provenance";prov.mkdir(parents=True,exist_ok=True)
    with (prov/(which+"-packages.txt")).open("w") as out:subprocess.run([py,"-m","pip","list","--format=freeze"],stdout=out,check=True)
    if which=="gpu":subprocess.run([py,"-c","import torch,vllm; assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(0); print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory)"],check=True)
def execute(stage,model):
    if all(done(stage,model,k) for k in plan(stage,model)):return
    if stage in ("transport","e4","live"):
        from network import Peer,transport
        for rep in range(3):
            keys=([t["task_id"] for t in read(DATA/"transport_input.json")["tasks"] if t["repetition"]==rep]
                  if stage=="transport" else [k for k in plan(stage,model) if k.split("/")[1]==str(rep)])
            if all(done(stage,model,k) for k in keys):continue
            with Peer(rep).session() as peer:
                if stage=="transport":transport(peer,rep)
                else:
                    from models import run_live
                    run_live(stage,model,peer,rep)
    elif stage in ("e3","e5"):
        cmd=[sys.executable,str(ROOT/"runner/models.py"),stage,model]
        rc=subprocess.run(cmd).returncode
        if stage=="e5" and rc==75:rc=subprocess.run(cmd).returncode
        if rc:raise RuntimeError(f"{stage} subprocess exit {rc}")
    elif stage=="heldout":
        from models import server
        work=attempt(stage,model)
        with server(model,work):
            failed=[]
            for m in dict.fromkeys(t["method"] for t in read(DATA/"heldout-plan.json")):
                cmd=[ROOT/".envs/client/bin/python",ROOT/"runner/heldout.py",model,m]
                rc=subprocess.run(cmd).returncode
                if rc:failed.append(m)
            if failed:raise RuntimeError("Held-out methods requiring resume: "+str(failed))
def run(stages,models):
    processed=set()
    OUT.mkdir(parents=True,exist_ok=True)
    stop=threading.Event()
    def watch():
        while not stop.wait(1200):
            try:snapshot()
            except Exception as e:
                save(OUT/"logs"/("checkpoint-error-"+stamp()+".json"),{"error":str(e)})
                print("Checkpoint or backup failed:",e,flush=True)
    with lock():
        baseline=OUT/"provenance/package.json"
        provenance={"manifest_sha256":sha(ROOT/"PACKAGE_SHA256.json"),"platform":platform.platform(),"python":sys.version}
        if baseline.exists() and read(baseline)["manifest_sha256"]!=provenance["manifest_sha256"]:raise ValueError("Different code package for this results directory")
        tally(deep=True)
        save(baseline,provenance)
        snapshot();thread=threading.Thread(target=watch,daemon=True);thread.start()
        failed=[]
        try:
            for stage in stages:
                for model in (["shared"] if stage=="transport" else models):
                    if (stage,model) not in set(panels()) or (stage,model) in processed:continue
                    processed.add((stage,model));print(stamp(),"starting",stage,model,flush=True)
                    try:execute(stage,model)
                    except Exception:
                        path=OUT/"logs"/f"failure-{stage}-{model}-{uuid.uuid4().hex}.json"
                        save(path,dict(stage=stage,model=model,utc=stamp(),traceback=traceback.format_exc()))
                        print("Stage failed; see",path,flush=True);failed.append((stage,model))
        finally:
            stop.set();thread.join();snapshot()
        return int(bool(failed))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["run","status","export","setup"])
    ap.add_argument("--env",choices=["gpu","client"])
    ap.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    ap.add_argument("--models",nargs="+",choices=list(MODELS),default=list(MODELS))
    a=ap.parse_args()
    if a.command=="setup":setup(a.env)
    elif a.command=="run":sys.exit(run(a.stages,a.models))
    elif a.command=="status":print(json.dumps({k:[x["accepted"],x["expected"]] for k,x in tally().items()},indent=2))
    elif a.command=="export":
        from report import archive
        with lock():print(archive())
