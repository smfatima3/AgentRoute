from scope_l40s import assigned
import contextlib
import hashlib
import io
import ipaddress
import math
import os
import random
import re
import shlex
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from common import ROOT,OUT,DATA,read,save,sha,attempt,done,commit

class Peer:
    def __init__(self,rep):
        import json
        peers=json.loads(os.environ.get("AGENTROUTE_PEERS","[]"))
        params=peers[rep] if len(peers)==3 else {}
        if len(peers) not in (0,3):raise ValueError("Supply a receiver for all three repetitions or use the single receiver settings.")
        host=params.get("ssh",os.environ.get("AGENTROUTE_PEER_SSH",""))
        if not re.fullmatch(r"[A-Za-z0-9][\w.@-]*",host):
            raise ValueError("Set PEER_SSH to your CPU peer SSH alias in the configuration cell.")
        ip=ipaddress.IPv4Address(params.get("ip",os.environ.get("AGENTROUTE_PEER_IP","")))
        if ip.is_loopback or ip.is_unspecified:raise ValueError("Use the reachable address of a second physical host.")
        self.addr=str(ip)
        self.base=f"https://{ip}:18443"
        self.ssh=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=20","-o","ServerAliveInterval=30",host]
        self.location=params.get("location",os.environ.get("AGENTROUTE_PEER_LOCATION","")).strip()
        self.sender=os.environ.get("AGENTROUTE_SENDER_LOCATION","").strip()
        if not self.location or not self.sender:raise ValueError("Set both actual location labels, including region or data center.")
        self.identity=OUT/"provenance"/f"peer-{rep}.json"
        identity=self.identity
        if not identity.exists():save(identity,dict(id=uuid.uuid4().hex,ip=self.addr,sender=self.sender,receiver=self.location))
        rec=read(identity)
        if (rec["ip"],rec["sender"],rec["receiver"])!=(self.addr,self.sender,self.location):
            raise ValueError("Peer or location changed. Use a fresh results directory for this cohort.")
        self.ident=rec["id"]
        self.rel=".agentroute-"+self.ident
    def remote(self,cmd,**kw):
        return subprocess.run(self.ssh+[cmd],check=True,**kw)
    def op(self,action,*args,**kw):
        cmd=shlex.join(["bash",self.rel+"/peer.sh",action,self.ident,*args])
        return self.remote(cmd,**kw)
    @contextlib.contextmanager
    def session(self):
        tar=io.BytesIO()
        with tarfile.open(fileobj=tar,mode="w") as z:
            for name in ("peer.sh","receiver.py","Dockerfile"):
                z.add(ROOT/"runner"/name,arcname=name)
        self.remote(f"umask 077 && mkdir -p {self.rel} && tar -xf - -C {self.rel}",input=tar.getvalue())
        machine=self.op("identity",stdout=subprocess.PIPE).stdout.strip()
        local=Path("/etc/machine-id")
        if local.is_file() and machine==local.read_bytes().strip():raise ValueError("Sender and receiver have the same machine identity.")
        observed=hashlib.sha256(machine).hexdigest()
        identity=self.identity; rec=read(identity)
        if rec.get("machine_hash",observed)!=observed:raise ValueError("SSH receiver changed since the first run.")
        save(identity,dict(rec,machine_hash=observed))
        self.op("setup",self.addr)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                self.ca=Path(tmp)/"cert.pem"
                self.ca.write_bytes(self.op("config","cert.pem",stdout=subprocess.PIPE).stdout)
                self.token=self.op("config","token",stdout=subprocess.PIPE).stdout.decode().strip()
                import requests
                for i in range(30):
                    try:
                        r=requests.post(self.base+"/echo",data=b"ready",verify=str(self.ca),headers={"Authorization":self.token},timeout=3)
                        r.raise_for_status()
                        if r.content!=b"ready":raise ValueError("Echo integrity failure")
                        break
                    except requests.ConnectionError:
                        if i==29:raise
                        time.sleep(1)
                yield self
        finally:
            try:self.shape("ordinary")
            finally:self.op("stop")
    def shape(self,mode):
        info=self.op("shape",mode,stdout=subprocess.PIPE).stdout.decode()
        if info.count("qdisc netem 7a10:")!={"ordinary":0,"live":1,"physical":2}[mode]:
            raise RuntimeError("Observed shaping differs from requested mode: "+info)
        return info
    def fetch(self,key,path):
        expected=self.op("end",key,stdout=subprocess.PIPE).stdout.decode().split()[0]
        with path.with_suffix(".part").open("wb") as f:self.op("fetch",key,stdout=f)
        tmp=path.with_suffix(".part")
        if tmp.stat().st_size<=24 or sha(tmp)!=expected:raise ValueError("Packet capture failed its transfer checksum")
        tmp.replace(path)
        path.with_suffix(".log").write_bytes(self.op("caplog",key,stdout=subprocess.PIPE).stdout)
        return expected
def transport(peer,repetition):
    import physical_node as node
    bundle=read(DATA/"transport_input.json")
    work=attempt("transport","shared")
    os.environ.update(AR_CA=str(peer.ca),AR_TOKEN=peer.token)
    url=peer.base+"/payload"
    peer.shape("ordinary")
    node.validate(url,work/"warmup.json")
    rows=[]
    for i,mode in enumerate(["ordinary","physical","ordinary"]):
        shape=peer.shape(mode)
        p=work/f"probe-{i}.json";node.validate(url,p)
        rows.append(dict(read(p),qdisc=shape))
    added=1000*(rows[1]["rtt_median_s"]-(rows[0]["rtt_median_s"]+rows[2]["rtt_median_s"])/2)
    bw=rows[1]["upload_mbit_s_median"]
    validation=work/"validation.json"
    save(validation,dict(probes=rows,added_ms=added,upload_mbit_s=bw,passed=35<=added<=65 and 8.5<=bw<=11.5,peer=peer.ident,placement="dedicated receiver veth, both directions"))
    if not read(validation)["passed"]:raise ValueError(f"Calibration outside original tolerances: {added:.2f} ms, {bw:.2f} Mbit/s")
    for rep in (repetition,):
        batch=[r for r in bundle["tasks"] if r["repetition"]==rep]
        random.Random(20261031+rep).shuffle(batch)
        for task in batch:
            key=task["task_id"]
            if key not in assigned("transport") or done("transport","shared",key):continue
            shape=peer.shape("ordinary" if task["mode"]=="ordinary" else "physical")
            rate=bundle["rates"][str(task["agents"])+"/"+task["mode"]][task["load"]]
            p=work/key
            capture_key=uuid.uuid4().hex
            save(work/(key+"-capture-start.json"),dict(key=capture_key,peer=peer.ident))
            peer.op("capture",capture_key)
            try:
                node.run(dict(task=task,records=bundle["records"][task["method"]],url=url,rate=rate,agents=task["agents"],steady_s=max(60,math.ceil(1000/rate)),warmup_s=10,scheduling_seed=20261031+rep),p)
            finally:
                p.mkdir(exist_ok=True)
                capture_hash=peer.fetch(capture_key,p/"receiver.pcap")
            metrics=read(p/"metrics.json")
            if metrics["scheduled"]<1000 or metrics["unfinished"]!=0:raise ValueError("Incomplete transport attempt "+key)
            commit("transport","shared",key,[p/"metrics.json",p/"receiver.pcap",p/"raw.json",validation,p/"events.jsonl"],rep=rep,qdisc=shape,peer=peer.ident,capture_sha256=capture_hash)
            print("Accepted transport",key,flush=True)
