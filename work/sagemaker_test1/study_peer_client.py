import base64
import json
import subprocess
import urllib.request
from pathlib import Path

class Peer:
    def __init__(self):
        folder=Path(__file__).resolve().parent
        config=json.loads((folder/"west-peer.json").read_text())
        self.ident=config["id"]
        self.urls=config["urls"]
        key=folder/".peer/client.pem"
        result=subprocess.run(["openssl","pkeyutl","-decrypt","-inkey",str(key),"-pkeyopt","rsa_padding_mode:oaep","-pkeyopt","rsa_oaep_md:sha256"],input=base64.b64decode(config["envelope"]),capture_output=True,check=True)
        keys=json.loads(result.stdout)
        self.data=keys["data"]
        self._control=keys["control"]

    def command(self, op, **kwargs):
        req=urllib.request.Request(self.urls["8002"],data=json.dumps(dict(op=op,**kwargs)).encode(),
            headers={"Authorization":self._control,"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=45) as res: return json.load(res)
