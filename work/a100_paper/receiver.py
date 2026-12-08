import hashlib
import hmac
import json
import ssl
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
key=None
class Handler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    disable_nagle_algorithm=True
    def log_message(self,*args):pass
    def do_POST(self):
        if not hmac.compare_digest(self.headers.get("Authorization",""),key):
            return self.send_error(403)
        size=int(self.headers.get("Content-Length","-1"))
        if not 0<=size<=10*1024**2 or self.path not in ("/echo","/payload"):
            return self.send_error(400)
        body=self.rfile.read(size)
        out=body if self.path=="/echo" else json.dumps(dict(sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),received_unix_ns=time.time_ns())).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(out)))
        self.end_headers()
        self.wfile.write(out)
def listener(address,config):
    global key
    key=(config/"token").read_text().strip()
    server=ThreadingHTTPServer(address,Handler)
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(config/"cert.pem",config/"key.pem")
    server.socket=context.wrap_socket(server.socket,server_side=True)
    return server
if __name__=="__main__":
    listener(("0.0.0.0",8443),Path("/config")).serve_forever()
