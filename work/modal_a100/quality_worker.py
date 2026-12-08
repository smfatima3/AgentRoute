"""One model per A100, with a durable log, per-unit receipts and a 20-minute checkpoint."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from common import OUT,MODELS,done,plan,save

model=sys.argv[1]
started=time.time_ns()
run=OUT/"provider"/str(started)
run.mkdir(parents=True)
stop=threading.Event()
state={"stage":"initialization","model":model,"sandbox":os.getenv("MODAL_SANDBOX_ID"),"region":os.getenv("MODAL_REGION"),"started_unix_ns":started}
stages=("e3","e5")
def checkpoint():
    counts={s:len(list((OUT/"runs"/model/s/"accepted").glob("*.json"))) for s in stages}
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    r=dict(state,utc=stamp,accepted=counts)
    save(run/"checkpoints"/(stamp+".json"),r);save(OUT/"provider"/"LATEST.json",r);os.sync()
def watch():
    while not stop.wait(1200):checkpoint()
try:
    checkpoint()
    threading.Thread(target=watch,daemon=True).start()
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,uuid","--format=csv,noheader"],text=True).strip()
    if "A100" not in gpu:raise RuntimeError("Expected an A100; received "+gpu)
    state["gpu"]=gpu;checkpoint()
    for s in stages:
        state["stage"]=s;checkpoint()
        if all(done(s,model,k) for k in plan(s,model)):continue
        cmd=[sys.executable,"-u","/paper/runner/models.py",s,model]
        with (run/(s+".log")).open("ab",buffering=0) as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            if s=="e5" and rc==75:
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:raise RuntimeError(f"{s} exited with code {rc}. See {s}.log")
        if not all(done(s,model,k) for k in plan(s,model)):raise ValueError(s+" incomplete")
    state["stage"]="complete"
except BaseException:
    state["stage"]="failed";save(run/"failure.json",{"traceback":traceback.format_exc()});raise
finally:
    stop.set();checkpoint()

