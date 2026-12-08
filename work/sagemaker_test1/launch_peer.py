import base64
import json
import os
import secrets
import subprocess
from pathlib import Path
import modal

here = Path(__file__).resolve().parent
root = here.parents[1]
out = root / "outputs/sagemaker_test1"
tag=os.environ.get("STUDY_PEER_ATTEMPT","")
if tag and tag!="-2": raise ValueError("Unknown attempt")
if tag:
    previous=json.loads((out/"west-peer.json").read_text())
    assert modal.Sandbox.from_id(previous["id"]).poll() is not None
reg = out / ("west-peer"+tag+".json")
if reg.exists():
    raise SystemExit("Peer already registered; inspect before retry.")
tasks = json.loads((root/"outputs/agentroute_five_experiments/transport_input.json").read_text())
ids = out / "west-task-ids.json"
ids.write_text(json.dumps([r["task_id"] for r in tasks["tasks"]]))
d,c = secrets.token_hex(24),secrets.token_hex(24)
openssl = r"C:\Program Files\Git\usr\bin\openssl.exe"
enc = subprocess.run([openssl,"pkeyutl","-encrypt","-pubin","-inkey",str(here/"peer-public.pem"),"-pkeyopt","rsa_padding_mode:oaep","-pkeyopt","rsa_oaep_md:sha256"],input=json.dumps({"data":d,"control":c}).encode(),capture_output=True,check=True).stdout
app = modal.App.lookup("agentroute-sagemaker-test1-peer", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").apt_install("iproute2","tcpdump")
image = image.add_local_file(here/"peer.py","/opt/peer.py",copy=True).add_local_file(ids,"/opt/ids.json",copy=True)
volume_name = "agentroute-aws-west-20261125"+tag
volume = modal.Volume.from_name(volume_name,create_if_missing=True,version=2)
peer = modal.Sandbox.create("python","/opt/peer.py",app=app,image=image,runtime="vm",region="us-west",cpu=1,memory=2048,timeout=43200,encrypted_ports=[8000,8001,8002],volumes={"/evidence":volume},secrets=[modal.Secret.from_dict({"STUDY_DATA":d,"STUDY_CONTROL":c})])
record = {"id":peer.object_id,"volume":volume_name,"envelope":base64.b64encode(enc).decode()}
reg.write_text(json.dumps(record,indent=2))
tunnels = peer.tunnels(timeout=180)
record["urls"]={str(n):tunnels[n].url for n in (8000,8001,8002)}
assert peer.exec("printenv","MODAL_REGION").stdout.read().strip()=="us-west"
reg.write_text(json.dumps(record,indent=2))
print("US-West CPU ready",peer.object_id,flush=True)
