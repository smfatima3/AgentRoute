"""Authenticated relay for live agent messages. Echoed payloads feed recipient inference."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import hmac,os,socket
class Relay(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    disable_nagle_algorithm=True
    def log_message(self,*args): pass
    def do_POST(self):
        if not hmac.compare_digest(self.headers.get('Authorization',''),os.environ['RELAY_SECRET']):
            return self.send_error(403)
        size=int(self.headers.get('Content-Length','0'))
        if not 0<=size<=10*1024*1024:return self.send_error(413)
        data=self.rfile.read(size)
        self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
ThreadingHTTPServer(('0.0.0.0',8000),Relay).serve_forever()
