"""Temporary study receiver. Control operations are limited to the frozen task IDs."""
import hashlib
import hmac
import json
import os
import secrets
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path("/evidence")
allowed = set(json.loads(Path("/opt/ids.json").read_text()))
data_key = os.environ["STUDY_DATA"]
control_key = os.environ["STUDY_CONTROL"]
guard = threading.Lock()
stopping = threading.Event()
capture = None
last_control = time.monotonic()

def save(name, value):
    path = root / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)
    subprocess.run(["sync", str(root)], check=True)

def control(req):
    global capture, last_control
    last_control = time.monotonic()
    op = req["op"]
    if op == "shape":
        mode = req["mode"]
        if mode == "ordinary":
            subprocess.run(["tc", "qdisc", "del", "dev", "eth0", "root"], capture_output=True)
        elif mode in ("physical", "fault"):
            delay = "25ms" if mode == "physical" else "50ms"
            subprocess.run(["tc","qdisc","replace","dev","eth0","root","netem","delay",delay,"rate","10mbit"],check=True)
        else:
            raise ValueError("unknown link mode")
        return {"mode":mode, "qdisc":subprocess.check_output(["tc","qdisc","show","dev","eth0"],text=True)}
    if op == "start_capture":
        task = req["task"]
        if task not in allowed or capture is not None:
            raise ValueError("invalid capture request")
        stem = task + "-" + secrets.token_hex(6)
        f = (root / (stem + ".stderr")).open("wb")
        proc = subprocess.Popen(["tcpdump","-i","eth0","-U","-s","128","-w",str(root / (stem + ".pcap")),"tcp","port","8000"],stderr=f)
        capture = (task, stem, proc, f)
        for _ in range(50):
            if "listening on" in (root / (stem + ".stderr")).read_text(errors="replace"): return {"capture":stem}
            if proc.poll() is not None: break
            time.sleep(.1)
        raise RuntimeError("capture failed readiness")
    if op == "stop_capture":
        if not capture or capture[0] != req["task"]:
            raise ValueError("capture does not match")
        task, stem, proc, f = capture
        proc.send_signal(signal.SIGINT)
        exit_code = proc.wait(timeout=20)
        f.close()
        capture = None
        packet_file = root / (stem + ".pcap")
        with packet_file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        result = {"task":task, "path":packet_file.name, "bytes":packet_file.stat().st_size,
                  "sha256":digest, "exit":exit_code, "diagnostic":(root/(stem+".stderr")).read_text()}
        save(stem+".json",result)
        return result
    if op == "finish":
        if capture: raise ValueError("capture still active")
        stopping.set()
    elif op != "status":
        raise ValueError("unknown command")
    return {"region":os.environ["MODAL_REGION"], "capture":capture[0] if capture else None}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def log_message(self, *args): pass
    def do_POST(self):
        port = self.server.server_port
        key = control_key if port == 8002 else data_key
        if not hmac.compare_digest(self.headers.get("Authorization",""),key):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 <= size <= (2048 if port == 8002 else 10*1024*1024): return self.send_error(413)
            body = self.rfile.read(size)
            if port == 8002:
                with guard: result = json.dumps(control(json.loads(body))).encode()
            elif port == 8001:
                result = body
            else:
                result = json.dumps({"sha256":hashlib.sha256(body).hexdigest(),"bytes":len(body),"received_unix_ns":time.time_ns()}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        except (KeyError, ValueError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
            self.send_error(400, type(exc).__name__)

if __name__ == "__main__":
    assert os.environ["MODAL_REGION"] == "us-west"
    servers = [ThreadingHTTPServer(("0.0.0.0", port),Handler) for port in (8000,8001,8002)]
    for server in servers:
        threading.Thread(target=server.serve_forever,daemon=True).start()
    save("boot.json",{"region":os.environ["MODAL_REGION"],"unix":time.time()})
    while not stopping.wait(10):
        if time.monotonic()-last_control>7200: break
    if capture:
        with guard: control({"op":"stop_capture","task":capture[0]})
    save("shutdown.json",{"unix":time.time(),"requested":stopping.is_set()})
