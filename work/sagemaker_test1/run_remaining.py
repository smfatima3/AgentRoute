"""Notebook-owned recovery using the frozen GPU image and one dedicated west peer."""
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from peer_runs import stage, client_args, root, runs
from study_peer_client import Peer

def snapshot():
    utc=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
    state={"utc":utc, "aws_e4_cells":len(list(runs.glob("e4-frozen-*/cell-*.json"))),
           "aws_e5_rows":len(list((runs/"e5-frozen").glob("row-*.json"))),
           "aws_transport_cases":len(list((runs/"transport").glob("accepted-*.json"))),
           "e5_verified":(runs/"e5-frozen/verification.json").exists()}
    for name in (utc+"-frozen","LATEST"):
        path=root/"checkpoints"/(name+".json")
        tmp=path.with_suffix(".new");tmp.write_text(json.dumps(state,indent=2));tmp.replace(path)

def main():
    peer=Peer()
    assert peer.command("status")["region"]=="us-west"
    stop=threading.Event()
    def watch():
        while not stop.wait(1200):
            snapshot()
            try: peer.command("status")
            except OSError as e: print("Checkpoint peer status:",type(e).__name__,flush=True)
    threading.Thread(target=watch,daemon=True).start()
    try:
        snapshot()
        e4=stage("frozen-e4",[sys.executable,str(root/"frozen_gpu.py"),"e4"])
        # Even if the GPU fails, the CPU replication has independent admission criteria.
        for attempt in range(2):
            code=stage("frozen-transport-"+str(attempt+1),client_args("run"))
            if code==0: break
            newest=max((runs/"transport").glob("attempt-*"),key=lambda p:p.name,default=None)
            if newest is None or not (newest/"failure.json").exists(): break
            error=json.loads((newest/"failure.json").read_text())
            if error["type"] not in ("TimeoutError","URLError","ConnectionError","RemoteDisconnected"): break
            active=peer.command("status")["capture"]
            if active: peer.command("stop_capture",task=active)
            time.sleep(15)
        print("exit codes",e4,code,flush=True)
    finally:
        stop.set()
        try:
            active=peer.command("status")["capture"]
            if active: peer.command("stop_capture",task=active)
            peer.command("finish")
        finally: snapshot()

if __name__=="__main__":
    with (runs/"network-controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
