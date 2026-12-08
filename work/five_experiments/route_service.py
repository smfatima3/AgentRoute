"""Small loopback routing service implementing the two frozen E4 routing arms."""
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from agentroute.evidence_policy import select_reports

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path!='/route':return self.send_error(404)
        size=int(self.headers.get('Content-Length','0'))
        if not 0<size<1048576:return self.send_error(413)
        request=json.loads(self.rfile.read(size))
        if request['method']=='cascade':
            chosen=select_reports(request['own'],request['peers'],'mcq')[:3]
        elif request['method']=='dense':
            chosen=request['peers']
        else:return self.send_error(400)
        body=json.dumps({'senders':[r['sender'] for r in chosen]}).encode()
        self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',8011),Handler).serve_forever()
