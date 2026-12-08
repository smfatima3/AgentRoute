"""Provider-side admissions for disjoint L40S and CPU transport jobs."""
import datetime
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time
import uuid
import modal

NAME=os.environ.get("AGENTROUTE_MODAL_APP","agentroute-l40s-dec02")
app=modal.App(NAME)
control=modal.Volume.from_name(NAME+"-control",create_if_missing=True,version=2)
pair_secret=modal.Secret.from_name(NAME+"-pair-root",required_keys=["AR_PAIR_ROOT"])
image=modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    from measurement_limit import deployment_scope
    local=Path(__file__).resolve().parents[2]/"outputs/agentroute_l40s"
    plan_path,sources=deployment_scope(local)
    image=image.add_local_file(plan_path,"/campaign/PLAN.json",copy=True).env({"AR_IMAGES":json.dumps(sources),"AGENTROUTE_MODAL_APP":NAME,"AR_SAVE_CHECKPOINTS":os.getenv("AR_SAVE_CHECKPOINTS","1")})
ENV={"AGENTROUTE_RESULTS":"/evidence","PYTHONPATH":"/paper/runner:/paper/study","HF_HOME":"/cache/hf","VLLM_USE_V1":"1","HF_HUB_DISABLE_XET":"1","PYTHONUNBUFFERED":"1"}
PEER_WAIT="""import json,os,time
from pathlib import Path
p=Path('/tmp/agentroute-link.json')
limit=time.monotonic()+480
while not p.exists():
    if time.monotonic()>limit:raise TimeoutError('Paired receiver did not become ready')
    time.sleep(1)
os.environ.update(json.loads(p.read_bytes()))
os.execvp('python3',['python3','-u','/paper/runner/run_worker.py'])
"""
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def note(label,state,**details):
    base=Path("/control")/label;base.mkdir(exist_ok=True,parents=True)
    value=json.dumps(dict(label=label,state=state,utc=utc(),**details))
    (base/(str(time.time_ns())+".json")).write_text(value)
    tmp=base/(uuid.uuid4().hex+".tmp");tmp.write_text(value);tmp.replace(base/"LATEST.json")
    control.commit()
def fetch(volume,name):
    try:return json.loads(b"".join(volume.read_file(name)))
    except (FileNotFoundError,modal.exception.NotFoundError):return {}
def lookup(name):
    try:return modal.Sandbox.from_name(NAME,name)
    except modal.exception.NotFoundError:return None
def complete(volume,job,plan_sha256):
    r=fetch(volume,"provider/LATEST.json")
    return r.get("plan_sha256")==plan_sha256 and r.get("state")=="complete" and r.get("primary")=={s:len(v) for s,v in job["targets"].items()} and all(r.get("reference_only",{}).get(s,0)==len(v) for s,v in job["reference_only"].items())
def run(label,is_transport,plan_sha256):
    data=Path("/campaign/PLAN.json").read_bytes()
    if hashlib.sha256(data).hexdigest()!=plan_sha256:
        raise ValueError("Submitted scope differs from the deployed campaign.")
    job=json.loads(data)["jobs"][label]
    kind=job["kind"];model=job["model"]
    if is_transport!=(kind=="transport"):raise ValueError("Wrong queue for "+label)
    images=json.loads(os.environ["AR_IMAGES"])
    name=NAME+"-"+label
    vol=modal.Volume.from_name(name,create_if_missing=True,version=2)
    if complete(vol,job,plan_sha256):
        note(label,"complete");return
    mounts={"/evidence":vol}
    if not is_transport:
        cache=modal.Volume.from_name(NAME+"-weights-"+model.lower())
        note(label,"waiting for weights")
        for i in range(360):
            if fetch(cache,"model-ready.json"):break
            if fetch(cache,"model-error.json"):raise RuntimeError("Weight download failed for "+model)
            time.sleep(10)
        else:raise TimeoutError("Pinned weights not ready for "+model)
        mounts["/cache"]=cache
    needs_peer=kind in ("transport","e4","live")
    private=[]
    if needs_peer:
        keys={key:hmac.new(os.environ["AR_PAIR_ROOT"].encode(),(label+"/"+key).encode(),hashlib.sha256).hexdigest() for key in ("PEER_ALLOC","PEER_DATA","PEER_ADMIN")}
        private=[modal.Secret.from_dict({k:keys[k] for k in ("PEER_DATA","PEER_ADMIN")})]
    imageset="transport" if is_transport else ("heldout" if kind=="heldout" else "inference")
    cmd=["python3","-u","-c",PEER_WAIT] if needs_peer else ["python3","-u","/paper/runner/run_worker.py"]
    params={"region":"us-east"} if needs_peer else {}
    if not is_transport:params["gpu"]="L40S"
    attempts=0;cutoff=time.monotonic()+23*3600
    while time.monotonic()<cutoff:
        sender=None;peer=None;launched=False;connected=False
        try:
            note(label,"requesting CPU sender" if is_transport else "requesting L40S",attempt=attempts+1)
            sender=lookup(name)
            if sender is None:
                sender=modal.Sandbox.create(*cmd,app=app,name=name,image=modal.Image.from_id(images[imageset]),volumes=mounts,env=dict(ENV,AR_LABEL=label,AR_SAVE_CHECKPOINTS=os.getenv("AR_SAVE_CHECKPOINTS","1")),secrets=private,cpu=2 if is_transport else 4,memory=4096 if is_transport else 49152,timeout=86400,tags={"campaign":NAME,"panel":kind,"label":label,"model":model},**params)
            launched=True
            note(label,"allocated",worker=sender.object_id,model=model,volume=name)
            if needs_peer:
                peer_name=name+"-peer"
                peer=lookup(peer_name)
                if sender.exec("test","-s","/tmp/agentroute-link.json").wait()!=0:
                    if peer is None:
                        pv=modal.Volume.from_name(peer_name,create_if_missing=True,version=2)
                        peer=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",app=app,name=peer_name,image=modal.Image.from_id(images["peer"]),runtime="vm",region="us-east",cpu=1,memory=1024,timeout=86400,secrets=private,env={"PYTHONPATH":"/paper/runner"},volumes={"/evidence":pv},encrypted_ports=[8000,8002],tags={"campaign":NAME,"panel":"receiver","label":label})
                    old=peer.tunnels(timeout=150)
                    links=json.dumps(dict(PEER_ID=peer.object_id,PEER_BASE=old[8000].url,PEER_CONTROL_URL=old[8002].url))
                    wire="import os,sys;from pathlib import Path;p=Path('/tmp/agentroute-link.tmp');p.write_text(sys.argv[1]);os.replace(p,'/tmp/agentroute-link.json')"
                    if sender.exec("python3","-c",wire,links).wait()!=0:raise RuntimeError("Unable to connect receiver")
            connected=True
            note(label,"executing",worker=sender.object_id,receiver=peer.object_id if peer else None,volume=name)
            sender.wait()
            code=sender.poll()
            for _ in range(6):
                if complete(vol,job,plan_sha256):
                    note(label,"complete",worker=sender.object_id);return
                if code!=0:break
                time.sleep(3)
            attempts+=1
            if code in (137,-2) and attempts<3:
                note(label,"retry after interruption",exit_code=code);continue
            raise RuntimeError(f"Worker exit {code}; inspect {name}/provider")
        except (modal.exception.ResourceExhaustedError,modal.exception.ConflictError) as exc:
            message=str(exc)
            if any(t in message.lower() for t in ("spend","billing","credit","payment")):
                note(label,"account blocked",detail=message[:300]);raise
            note(label,"waiting for capacity",detail=message[:240])
            if not connected and sender is not None and sender.poll() is None:sender.terminate(wait=True)
            time.sleep(60)
        except Exception as exc:
            note(label,"needs review",detail=re.sub(r"https?://\S+","[url]",str(exc))[:300],worker=sender.object_id if sender else None)
            if not connected and launched and sender is not None and sender.poll() is None:sender.terminate(wait=True)
            raise
        finally:
            # A preempted supervisor can exit while its detached pair is still collecting.
            if peer is not None and sender is not None and sender.poll() is not None and peer.poll() is None:
                peer.terminate(wait=True)
    note(label,"time window elapsed")
    raise TimeoutError("Admission window elapsed")
@app.function(name="gpu_job",image=image,volumes={"/control":control},secrets=[pair_secret],cpu=.125,memory=256,timeout=86400,max_containers=int(os.getenv("AR_GPU_WORKERS","8")),retries=0)
def gpu_job(label,plan_sha256):
    return run(label,False,plan_sha256)
@app.function(name="transport_job",image=image,volumes={"/control":control},secrets=[pair_secret],cpu=.125,memory=256,timeout=86400,max_containers=int(os.getenv("AR_TRANSPORT_WORKERS","3")),retries=0)
def transport_job(label,plan_sha256):
    return run(label,True,plan_sha256)

