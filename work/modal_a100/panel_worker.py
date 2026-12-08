"""Execute a disjoint registered panel and preserve raw and accepted evidence."""
import datetime
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import requests
from common import OUT,done,plan,save,sha
class TunnelPeer:
    def __init__(self):
        self.base=os.environ["PEER_BASE"].rstrip("/")
        self.admin=os.environ["PEER_CONTROL_URL"].rstrip("/")
        self.ca=requests.certs.where()
        self.ident=os.environ["PEER_ID"]
        self.token=os.environ["PEER_DATA"]
        self.headers={"Authorization":os.environ["PEER_ADMIN"]}
    def command(self,op,**kw):
        r=requests.post(self.admin,json=dict(op=op,**kw),headers=self.headers,timeout=45)
        r.raise_for_status()
        return r.json()
    def ready(self):
        for i in range(36):
            try:
                status=self.command("status")
                r=requests.post(self.base+"/echo",data=b"AgentRoute-ready",headers={"Authorization":self.token},timeout=10)
                r.raise_for_status()
                if r.content!=b"AgentRoute-ready":raise ValueError("Echo mismatch")
                return status
            except requests.RequestException:
                if i==35:raise
                time.sleep(3)
    def shape(self,mode):
        value=self.command("shape",mode=mode)["qdisc"]
        if value.count("qdisc netem 7a10:")!={"ordinary":0,"live":1,"physical":2}[mode]:raise ValueError("Network shaping mismatch")
        return value
    def op(self,action,key):return self.command(action,key=key)
    def fetch(self,key,path):
        rec=self.command("end",key=key)
        path.with_suffix(".log").write_text(rec["log"])
        with requests.get(self.admin+"/"+key,headers=self.headers,timeout=120,stream=True) as r:
            r.raise_for_status()
            tmp=path.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(2**20):f.write(chunk)
        if tmp.stat().st_size!=rec["size"] or rec["size"]<=24 or sha(tmp)!=rec["sha256"]:
            raise ValueError("Packet capture failed checksum or is empty")
        tmp.replace(path)
        return rec["sha256"]
def main():
    stage,model,rep=sys.argv[1:]
    stamp=lambda:datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work=OUT/"provider"/str(time.time_ns())
    work.mkdir(parents=True)
    state=dict(stage=stage,model=model,repetition=rep,region=os.getenv("MODAL_REGION"),status="starting")
    stop=threading.Event()
    def checkpoint():
        rec=dict(state,utc=stamp(),accepted=sum(1 for p in (OUT/"runs"/model/stage/"accepted").rglob("*.json")))
        save(work/"checkpoints"/(rec["utc"]+".json"),rec)
        save(OUT/"provider/LATEST.json",rec)
    def checkpoints():
        while not stop.wait(1200):checkpoint()
    checkpoint()
    threading.Thread(target=checkpoints,daemon=True).start()
    peer=None
    try:
        if stage=="heldout":
            from loopback_setup import setup
            setup()
            from campaign import execute
            execute(stage,model)
            if not all(done(stage,model,k) for k in plan(stage,model)):raise ValueError("Incomplete held-out panel")
        else:
            peer=TunnelPeer()
            status=peer.ready()
            save(work/"peer.json",dict(receiver=peer.ident,receiver_region=status["region"],sender_region=state["region"],capture="dedicated TLS veth",gateway="Modal encrypted TCP tunnels"))
            if not state["region"] or status["region"]!=state["region"]:raise ValueError("Sender and receiver region mismatch")
            state["status"]="running";checkpoint()
            if stage=="transport":
                from network import transport
                transport(peer,int(rep))
            else:
                from models import run_live
                run_live(stage,model,peer,int(rep))
        state["status"]="complete"
    except BaseException:
        state["status"]="failed"
        save(work/"failure.json",dict(traceback=traceback.format_exc()))
        raise
    finally:
        if peer:
            try:peer.command("finish")
            except Exception as exc:save(work/"cleanup.json",dict(error=type(exc).__name__))
        stop.set()
        checkpoint()
if __name__=="__main__":
    sys.stdout.reconfigure(line_buffering=True)
    # Store the entire worker diagnostic on its own persistent volume.
    p=OUT/"provider";p.mkdir(exist_ok=True,parents=True)
    with (p/("worker-"+str(time.time_ns())+".log")).open("ab",buffering=0) as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        main()

