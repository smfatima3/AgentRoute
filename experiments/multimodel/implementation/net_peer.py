"""Isolated receiver control plane. Packet captures cover only the TLS data veth."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

root=Path("/evidence/peer")/str(time.time_ns())
root.mkdir(parents=True)
cfg=Path("/tmp/agentroute-peer")
cfg.mkdir(mode=0o700)
os.umask(0o077)
net=["ip","netns","exec","arpeer"]
stop=threading.Event()
lock=threading.Lock()
capture=None
children=[]
def call(*args):
    return subprocess.check_output(list(args),stderr=subprocess.STDOUT,text=True)
def shape(mode):
    if mode not in ("ordinary","live","physical"):
        raise ValueError("unknown link condition")
    info=[]
    for prefix,dev,side in (([],"arhost","host"),(net,"arrecv","peer")):
        cmd=prefix+["tc","qdisc"]
        previous=call(*cmd,"show","dev",dev)
        if "qdisc netem 7a10:" in previous:
            call(*cmd,"del","dev",dev,"root")
        if mode=="physical" or (mode=="live" and side=="peer"):
            call(*cmd,"add","dev",dev,"root","handle","7a10:","netem","delay","50ms" if mode=="live" else "25ms","rate","10mbit")
        info.append(call(*cmd,"show","dev",dev))
    return "".join(info)
def control(req):
    global capture
    op=req["op"]
    if op=="status":return {"region":os.getenv("MODAL_REGION"),"task":os.getenv("MODAL_TASK_ID"),"data_tls":True}
    if op=="finish":
        stop.set()
        return {"stopping":True}
    if op=="shape":return {"qdisc":shape(req["mode"])}
    key=req["key"]
    if not re.fullmatch("[a-f0-9]{32}",key):raise ValueError("invalid capture id")
    p=root/(key+".pcap")
    log=root/(key+".log")
    if op=="capture":
        if capture or p.exists():raise ValueError("capture already exists")
        with log.open("wb") as f:
            proc=subprocess.Popen(net+["tcpdump","-Z","root","-U","-i","arrecv","-s","128","-w",str(p),"tcp","port","8443"],stderr=f)
        capture=(key,proc)
        for _ in range(80):
            if "listening on" in log.read_text():return {"ready":True}
            if proc.poll() is not None:break
            time.sleep(.1)
        raise RuntimeError("packet capture failed readiness")
    if op=="end" and capture and capture[0]==key:
        proc=capture[1]
        proc.send_signal(signal.SIGINT)
        if proc.wait(timeout=30)!=0:raise RuntimeError("packet capture failed")
        capture=None
        with p.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        info={"size":p.stat().st_size,"sha256":digest,"log":log.read_text()}
        (root/(key+".json")).write_text(json.dumps(info))
        return info
    raise ValueError("invalid operation")
class Admin(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def authorized(self):return hmac.compare_digest(self.headers.get("Authorization",""),os.environ["PEER_ADMIN"])
    def do_POST(self):
        if not self.authorized():return self.send_error(403)
        try:
            size=int(self.headers["Content-Length"])
            if not 0<size<=2048:return self.send_error(400)
            with lock:result=control(json.loads(self.rfile.read(size)))
            data=json.dumps(result).encode()
            self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
        except Exception as exc:
            print("Control error",repr(exc),flush=True)
            self.send_error(400,type(exc).__name__)
    def do_GET(self):
        if not self.authorized():return self.send_error(403)
        if not re.fullmatch("/[a-f0-9]{32}",self.path):return self.send_error(404)
        key=self.path[1:]
        if not (root/(key+".json")).exists():return self.send_error(404)
        path=root/(key+".pcap")
        self.send_response(200);self.send_header("Content-Length",str(path.stat().st_size));self.end_headers()
        with path.open("rb") as f:
            while block:=f.read(2**20):self.wfile.write(block)
def main():
    import sys
    call("ip","netns","add","arpeer")
    call("ip","link","add","arhost","type","veth","peer","name","arrecv")
    call("ip","link","set","arrecv","netns","arpeer")
    for prefix,dev,addr in (([],"arhost","10.231.47.1/30"),(net,"arrecv","10.231.47.2/30")):
        call(*prefix,"ip","addr","add",addr,"dev",dev)
        call(*prefix,"ip","link","set",dev,"up")
    call(*net,"ip","link","set","lo","up")
    shape("physical")
    shape("ordinary")
    (cfg/"token").write_text(os.environ["PEER_DATA"])
    call("openssl","req","-x509","-newkey","rsa:2048","-nodes","-days","3","-subj","/CN=10.231.47.2","-addext","subjectAltName=IP:10.231.47.2","-keyout",str(cfg/"key.pem"),"-out",str(cfg/"cert.pem"))
    children.append(subprocess.Popen(net+[sys.executable,"-c","from pathlib import Path;from receiver import listener;listener(('10.231.47.2',8443),Path('/tmp/agentroute-peer')).serve_forever()"]))
    children.append(subprocess.Popen(["socat","TCP4-LISTEN:8000,reuseaddr,fork,nodelay","OPENSSL:10.231.47.2:8443,cafile=/tmp/agentroute-peer/cert.pem,commonname=10.231.47.2,nodelay"]))
    http=ThreadingHTTPServer(("0.0.0.0",8002),Admin)
    http.timeout=1
    while not stop.is_set():
        if any(proc.poll() is not None for proc in children):raise RuntimeError("receiver process exited")
        http.handle_request()
if __name__=="__main__":
    try:main()
    finally:
        for proc in children:proc.terminate()

