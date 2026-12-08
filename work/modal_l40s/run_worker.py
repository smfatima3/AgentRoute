"""Execute a resume shard on one real L40S or CPU sender. Persist each receipt."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
from common import OUT,ROOT,STUDY,done,directory,read,save,sha,verify_receipt
from scope_l40s import job
def sync():
    subprocess.run(["sync","/evidence"],check=True,timeout=120)
def main():
    label=os.environ["AR_LABEL"]
    spec=job();kind=spec["kind"];model=spec["model"]
    clock=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    run=OUT/"provider"/str(time.time_ns())
    run.mkdir(parents=True,exist_ok=False)
    state=dict(started=clock(),label=label,kind=kind,model=model,rep=spec["rep"],state="starting",region=os.getenv("MODAL_REGION"),sandbox=os.getenv("MODAL_SANDBOX_ID"))
    state["plan_sha256"]=sha(ROOT/"inputs/L40S_PLAN.json")
    save_checkpoints = os.getenv("AR_SAVE_CHECKPOINTS", "1") != "0"
    def publish():
        counts={};extras={}
        for stage,targets in spec["targets"].items():
            base=directory(stage,model)/"accepted"
            keys={p.relative_to(base).as_posix()[:-5] for p in base.rglob("*.json")}
            counts[stage]=len(keys.intersection(targets))
            extras[stage]=len(keys.intersection(spec["reference_only"].get(stage,[])))
        row=dict(state,utc=clock(),primary=counts,reference_only=extras)
        if save_checkpoints:
            save(run/"checkpoints"/(str(time.time_ns())+".json"),row)
        save(OUT/"provider/LATEST.json",row)
        sync()
    stop=threading.Event()
    def watch():
        while not stop.wait(1200):
            try:publish()
            except Exception:save(run/"checkpoint-error.json",dict(traceback=traceback.format_exc()))
    def child(args,log,env=None):
        with (run/log).open("ab",buffering=0) as out:return subprocess.run(args,stdout=out,stderr=subprocess.STDOUT,env=env).returncode
    publish()
    thread=threading.Thread(target=watch,daemon=True) if save_checkpoints else None
    if thread:thread.start()
    peer=None
    try:
        if kind!="transport":
            gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,uuid","--format=csv,noheader"],text=True).strip()
            if "L40S" not in gpu:raise RuntimeError("Requested L40S, received "+gpu)
            state["gpu"]=gpu
        if kind in ("e4","live","transport"):
            from panel_worker import TunnelPeer
            peer=TunnelPeer()
            identity=peer.ready()
            if not state["region"] or identity["region"]!=state["region"]:raise ValueError("Sender/receiver region mismatch")
            save(run/"peer.json",dict(sender=state["sandbox"],receiver=peer.ident,receiver_region=identity["region"],sender_region=state["region"],placement="dedicated receiver veth, provider TLS tunnels"))
        state["state"]="running";publish()
        if kind=="quality":
            for stage in ("e3","e5"):
                state["stage"]=stage;publish()
                keys=spec["targets"][stage]+spec["reference_only"].get(stage,[])
                if all(done(stage,model,k) for k in keys):continue
                cmd=[sys.executable,"-u",str(ROOT/"runner/models.py"),stage,model]
                rc=child(cmd,stage+".log")
                if rc==75 and stage=="e5":rc=child(cmd,stage+".log")
                if rc:raise RuntimeError(stage+" exit "+str(rc))
        elif kind=="heldout":
            from models import server
            # Only the local client subprocesses need a bearer header for the loopback endpoint.
            env=dict(os.environ,VLLM_API_KEY=secrets.token_hex(32),CUDA_VISIBLE_DEVICES="")
            seed=Path("/paper/seeds")/label
            if seed.is_dir():
                for f in seed.rglob("*"):
                    if not f.is_file():continue
                    dest=OUT/f.relative_to(seed)
                    if dest.exists() and sha(dest)!=sha(f):raise RuntimeError("Incompatible saved fit")
                    if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
            with server(model,run):
                failures=[]
                for m in spec["methods"]:
                    state["method"]=m;publish()
                    args=[str(ROOT/".envs/client/bin/python"),"-u",str(ROOT/"runner/heldout.py"),model,m]
                    status=child(args,m+".log",env=env)
                    if status:failures.append((m,status))
                if failures:raise RuntimeError("Incomplete held-out methods: "+str(failures))
        elif kind=="transport":
            from network import transport
            transport(peer,spec["rep"])
        else:
            from models import run_live
            run_live(kind,model,peer,spec["rep"])
        for s,keys in spec["targets"].items():
            for k in keys+spec["reference_only"].get(s,[]):
                verify_receipt(directory(s,model)/"accepted"/(k+".json"),deep=True)
        state["state"]="complete"
    except BaseException:
        state["state"]="failed"
        save(run/"failure.json",dict(traceback=traceback.format_exc()))
        raise
    finally:
        if peer:
            try:peer.command("finish")
            except Exception as exc:save(run/"peer-cleanup.json",dict(error=type(exc).__name__))
        stop.set()
        if thread:thread.join(timeout=130)
        publish()
if __name__=="__main__":
    log=OUT/"provider"/("worker-"+str(time.time_ns())+".log")
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open("ab",buffering=0) as out:
        os.dup2(out.fileno(),1);os.dup2(out.fileno(),2)
        main()

