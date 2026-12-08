"""Serialize measurements on the shared link. E5 runs alongside link validation."""
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from study_peer_client import Peer

root=Path(__file__).resolve().parent
runs=root/"runs"
logs=root/"logs"
stop=threading.Event()
def checkpoint():
    stamp=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
    data={"utc":stamp,"e5_rows":len(list((runs/"e5-native").glob("row-*.json"))),
          "e4_aws_cells":len(list(runs.glob("e4-*/cell-*.json"))),
          "transport_aws_accepted":len(list((runs/"transport").glob("accepted-*.json"))),
          "transport_attempts":len(list((runs/"transport").glob("attempt-*"))),
          "phase_receipts":sorted(p.name for p in (root/"checkpoints").glob("stage-*.json"))}
    for name in (stamp,"LATEST"):
        path=root/"checkpoints"/(name+".json")
        tmp=path.with_suffix(".partial")
        tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def watch():
    while not stop.wait(1200): checkpoint()

def stage(name,cmd):
    start=time.time()
    with (logs/(name+".log")).open("ab") as f:
        code=subprocess.run(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT).returncode
    (root/"checkpoints"/("stage-"+name+".json")).write_text(json.dumps({"start":start,"finish":time.time(),"exit":code}))
    checkpoint()
    return code

def client_args(phase):
    return ["docker","run","--rm","--user","0","--cap-add=NET_ADMIN","--cpus=1","--memory=2g",
            "-e","PYTHONDONTWRITEBYTECODE=1","-v",str(root)+":/campaign:ro","-v",str(runs/"transport")+":/evidence",
            "agentroute-test1-transport:1","python","/campaign/transport_aws.py",phase]

def main():
    peer=Peer()
    if peer.command("status")["region"]!="us-west": raise RuntimeError("Wrong peer region")
    (runs/"transport").mkdir(exist_ok=True)
    checkpoint()
    threading.Thread(target=watch,daemon=True).start()
    try:
        build=stage("transport-image",["docker","build","-t","agentroute-test1-transport:1",str(root/"transport-image")])
        if build==0: stage("link-calibration",client_args("calibrate"))
        stage("e4-faults",[sys.executable,str(root/"aws_gpu.py"),"e4"])
        # Revalidate in the same namespace as the measured runs before admitting any cell.
        if build==0: stage("physical-transport",client_args("run"))
    finally:
        stop.set()
        try: peer.command("finish")
        finally: checkpoint()

if __name__=="__main__":
    with (runs/"network-controller.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
