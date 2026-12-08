"""Submit disjoint panels. Every paid worker has a hard timeout and its own evidence volume."""
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import sys
import time
import modal
from modal.exception import NotFoundError
from launch import NAME,app,bundle,here,record,registry

def attach(image):
    for d in ("study","runner","inputs"):
        image=image.add_local_dir(bundle/d,"/paper/"+d,copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
    return image.add_local_file(here/"panel_worker.py","/paper/runner/panel_worker.py",copy=True).add_local_file(here/"loopback_setup.py","/paper/runner/loopback_setup.py",copy=True)
def cpus():
    return modal.Image.debian_slim(python_version="3.12").apt_install("iproute2","tcpdump","socat","openssl","iputils-ping","ca-certificates")
def worker_env():
    return {"AGENTROUTE_RESULTS":"/evidence","PYTHONPATH":"/paper/study:/paper/runner","HF_HOME":"/cache/hf","VLLM_USE_V1":"1","HF_HUB_DISABLE_XET":"1","PYTHONUNBUFFERED":"1"}
def lookup(name):
    try:return modal.Sandbox.from_name(NAME,name)
    except NotFoundError:return None
def submit(stage,model,rep,image,peer_image):
    label="-".join([stage,model.lower(),str(rep)])
    name=NAME+"-"+label
    p=registry/(name+".json")
    if p.exists():
        current=json.loads(p.read_text())
        print(label,"registered",current["id"],modal.Sandbox.from_id(current["id"]).poll(),flush=True)
        return
    vol=modal.Volume.from_name(name,create_if_missing=True,version=2)
    va={"/evidence":vol}
    compute={}
    if stage!="transport":
        va["/cache"]=modal.Volume.from_name(NAME+"-hf-"+model.lower(),create_if_missing=True,version=2)
        compute=dict(gpu="A100-80GB")
    if stage!="heldout":compute["region"]="us-east"
    links={}
    receiver=None
    if stage!="heldout":
        # Pair-scoped secrets are stored only in the ACL-restricted credentials directory.
        path=Path(os.environ["MODAL_CONFIG_PATH"]).parent/(label+"-pair.json")
        if not path.exists():
            with path.open("x") as f:json.dump({k:secrets.token_hex(32) for k in ("PEER_DATA","PEER_ADMIN")},f)
        links=json.loads(path.read_text())
    private=[modal.Secret.from_dict(links)] if links else []
    # Allocate the GPU first, so a queued GPU never holds an idle CPU receiver.
    worker=lookup(name)
    if worker is None:
        cmd=["python3","-u","/paper/runner/panel_worker.py",stage,model,str(rep)]
        if links:
            cmd=["python3","-u","-c","import os,sys,time,json; from pathlib import Path; p=Path('/tmp/ar-peer.json'); start=time.monotonic(); exec('while not p.exists():\\n if time.monotonic()-start>720: raise TimeoutError(\\'receiver did not start\\')\\n time.sleep(1)'); os.environ.update(json.loads(p.read_bytes())); os.execvp(sys.argv[1],sys.argv[1:])",*cmd]
        worker=modal.Sandbox.create(*cmd,app=app,name=name,image=image,timeout=86400,volumes=va,env=worker_env(),secrets=private,cpu=4 if compute.get("gpu") else 2,memory=65536 if compute.get("gpu") else 4096,tags={"study":NAME,"panel":stage,"model":model,"rep":str(rep)},**compute)
    elif links:
        if worker.exec("true").wait()!=0:raise RuntimeError("Registered sender failed its allocation check")
    rec=dict(id=worker.object_id,volume=name,app=NAME,image=image.object_id,panels=[stage],model=model,repetition=rep,workspace="shahmuhammadali590",registered_unix=time.time())
    record(registry/(name+".allocated.json"),rec)
    try:
        if links:
            peer_name=name+"-peer"
            receiver=lookup(peer_name)
            if receiver is None:
                rv=modal.Volume.from_name(peer_name,create_if_missing=True,version=2)
                receiver=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",name=peer_name,app=app,runtime="vm",region="us-east",image=peer_image,encrypted_ports=[8000,8002],volumes={"/evidence":rv},env={"PYTHONPATH":"/paper/runner"},secrets=private,timeout=86400,cpu=1,memory=1024,tags={"study":NAME,"panel":"receiver","rep":str(rep),"model":model})
            rec.update(receiver=receiver.object_id,receiver_volume=peer_name)
            record(registry/(name+".allocated.json"),rec)
            t=receiver.tunnels(timeout=90)
            payload=dict(PEER_ID=receiver.object_id,PEER_BASE=t[8000].url,PEER_CONTROL_URL=t[8002].url)
            proc=worker.exec("python3","-c","import os,sys;open('/tmp/ar-peer.tmp','w').write(sys.argv[1]);os.replace('/tmp/ar-peer.tmp','/tmp/ar-peer.json')",json.dumps(payload))
            if proc.wait()!=0:raise RuntimeError("Worker could not receive its peer settings")
        record(p,rec)
        print(label,"submitted",worker.object_id,"receiver",rec.get("receiver"),flush=True)
    except BaseException:
        if receiver:receiver.terminate()
        worker.terminate()
        raise
def main():
    mode=sys.argv[1]
    with modal.enable_output():
        pi=None
        if mode!="heldout":
            pi=cpus().add_local_file(bundle/"runner/receiver.py","/paper/runner/receiver.py",copy=True).add_local_file(here/"net_peer.py","/paper/runner/net_peer.py",copy=True).build(app)
        if mode=="transport":
            img=attach(modal.Image.debian_slim(python_version="3.12").pip_install("requests==2.32.5")).build(app)
            jobs=[("transport","shared",i) for i in range(3)]
        else:
            img=modal.Image.from_registry("vllm/vllm-openai:v0.8.5").entrypoint([])
            if mode=="heldout":
                img=img.add_local_file(bundle/"inputs/client.lock","/tmp/ar-client.lock",copy=True).run_commands("python3 -m virtualenv --version >/dev/null 2>&1 || python3 -m pip install virtualenv","python3 -m virtualenv /paper/.envs/client","/paper/.envs/client/bin/python -m pip install -r /tmp/ar-client.lock","/paper/.envs/client/bin/python -m pip check")
                jobs=[("heldout",model,0) for model in ("8B","14B")]
            else:
                jobs=[(s,m,i) for i in range(3) for s,m in (("e4","1.7B"),("live","8B"),("live","14B"),("e4","8B"),("e4","14B"))]
            img=attach(img).build(app)
        with concurrent.futures.ThreadPoolExecutor(min(len(jobs),3)) as pool:
            futures={pool.submit(submit,*job,img,pi):job for job in jobs}
            failed=[]
            for fut in concurrent.futures.as_completed(futures):
                try:fut.result()
                except Exception as exc:
                    failed.append(futures[fut])
                    print("SUBMISSION ERROR",futures[fut],type(exc).__name__,str(exc),flush=True)
            if failed:raise RuntimeError("Pending submissions: "+str(failed))
if __name__=="__main__":main()

