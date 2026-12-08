"""One durable admission task per evidence shard. No study worker receives account credentials."""
import json
import os
from pathlib import Path
import secrets
import time
import uuid
import modal
from modal.exception import ConflictError,NotFoundError,ResourceExhaustedError
prefix="agentroute-paper-a100-dec01"
app=modal.App("agentroute-a100-admission-dec01")
labels=[f"quality-{m}" for m in ("8b","14b")]+[f"heldout-{m}-0" for m in ("8b","14b")]+[f"transport-shared-{r}" for r in range(3)]+[f"{s}-{m}-{r}" for s,ms in (("e4",("1.7b","8b","14b")),("live",("8b","14b"))) for m in ms for r in range(3)]
env={"AGENTROUTE_RESULTS":"/evidence","PYTHONPATH":"/paper/study:/paper/runner","HF_HOME":"/cache/hf","VLLM_USE_V1":"1","HF_HUB_DISABLE_XET":"1","PYTHONUNBUFFERED":"1"}
control=modal.Volume.from_name(prefix+"-admission",create_if_missing=True,version=2)
image=modal.Image.debian_slim(python_version="3.12")
permissions=[]
if modal.is_local():
    here=Path(__file__).resolve().parent
    registry=here.parents[1]/"outputs/agentroute_modal_a100"
    inv=json.loads((registry/"STATUS.json").read_text())
    examples={"quality":"quality-14b","heldout":"heldout-8b-0","network":"live-8b-0","transport":"transport-shared-2","receiver":"transport-shared-0-peer"}
    images={k:next(r["image"] for r in inv["workers"] if r["name"]==prefix+"-"+name) for k,name in examples.items()}
    tokens={}
    for label in labels:
        if label.startswith(("quality","heldout")):continue
        path=Path(os.environ["MODAL_CONFIG_PATH"]).parent/(label+"-pair.json")
        if not path.exists():
            try:
                with path.open("x") as f:json.dump({k:secrets.token_hex(32) for k in ("PEER_DATA","PEER_ADMIN")},f)
            except FileExistsError:pass
        tokens[label]=json.loads(path.read_text())
    permissions=[modal.Secret.from_dict({"AR_PAIRS":json.dumps(tokens)})]
    image=image.env({"AR_IMAGES":json.dumps(images)}).add_local_file(here/"loopback_setup.py","/opt/loopback_setup.py",copy=True)
def lookup(app_name,name):
    try:return modal.Sandbox.from_name(app_name,name)
    except NotFoundError:return None
def write(label,state,**data):
    d=Path("/control")/label;d.mkdir(parents=True,exist_ok=True)
    row=dict(state=state,unix=time.time(),**data)
    p=d/(str(time.time_ns())+".json");p.write_text(json.dumps(row))
    tmp=d/(uuid.uuid4().hex+".tmp");tmp.write_text(json.dumps(row));tmp.replace(d/"LATEST.json")
    control.commit()
def receipt_complete(vol,stage):
    try:r=json.loads(b"".join(vol.read_file("provider/LATEST.json")))
    except (FileNotFoundError,NotFoundError,ValueError):return False
    if r.get("status",r.get("stage"))!="complete":return False
    expected={"quality":{"e3":1008,"e5":12},"transport":30,"e4":20,"live":90,"heldout":1540}[stage]
    return r.get("accepted")==expected
@app.function(image=image,secrets=permissions,volumes={"/control":control},cpu=.125,memory=256,timeout=86400,max_containers=22,retries=0)
def supervise(label):
    if label not in labels:raise ValueError(label)
    started=time.monotonic()
    stage,m,*rest=label.split("-")
    model={"shared":"shared","1.7b":"1.7B","8b":"8B","14b":"14B"}[m]
    rep=rest[0] if rest else "0"
    name=prefix+"-"+label
    target=modal.App.lookup(prefix)
    vol=modal.Volume.from_name(name,create_if_missing=True,version=2)
    images=json.loads(os.environ["AR_IMAGES"])
    links=json.loads(os.environ["AR_PAIRS"]).get(label,{})
    private=[modal.Secret.from_dict(links)] if links else []
    attempts=0
    write(label,"admitted")
    while time.monotonic()-started<23.5*3600:
        if receipt_complete(vol,stage):
            write(label,"complete")
            return
        worker=lookup(prefix,name)
        try:
            if worker is None:
                mounts={"/evidence":vol}
                opts={}
                if stage!="transport":
                    opts.update(gpu="A100-80GB")
                    mounts["/cache"]=modal.Volume.from_name(prefix+"-hf-"+m,create_if_missing=True,version=2)
                if links:opts["region"]="us-east"
                run=["python3","-u","/paper/runner/panel_worker.py",stage,model,rep]
                if stage=="quality":run=["python3","-u","/paper/runner/quality_worker.py",model]
                if stage=="heldout":
                    config=Path("/opt/loopback_setup.py").read_text()
                    run=["python3","-c",config+"\nimport os,sys;os.execvp(sys.argv[1],sys.argv[1:])",*run]
                if links:
                    wait="import json,os,sys,time;from pathlib import Path;p=Path('/tmp/ar-peer.json');until=time.monotonic()+720;exec('while not p.is_file():\\n if time.monotonic()>until:raise TimeoutError(\\'peer setup timed out\\')\\n time.sleep(1)');os.environ.update(json.loads(p.read_bytes()));os.execvp(sys.argv[1],sys.argv[1:])"
                    run=["python3","-u","-c",wait,*run]
                write(label,"requesting allocation",attempt=attempts)
                worker=modal.Sandbox.create(*run,app=target,name=name,image=modal.Image.from_id(images[stage if stage in ("transport","heldout","quality") else "network"]),volumes=mounts,secrets=private,env=env,timeout=86400,cpu=2 if stage=="transport" else 4,memory=4096 if stage=="transport" else 65536,tags={"study":prefix,"panel":stage,"model":model,"rep":rep},**opts)
            if links:
                # The provider can return an as-yet unscheduled Sandbox by name.
                # Check in its own filesystem before allocating a paired receiver.
                probe=worker.exec("test","-s","/tmp/ar-peer.json")
                if probe.wait()!=0:
                    peer_name=name+"-peer"
                    peer=lookup(prefix,peer_name)
                    if peer is None:
                        pv=modal.Volume.from_name(peer_name,create_if_missing=True,version=2)
                        peer=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",app=target,name=peer_name,runtime="vm",region="us-east",image=modal.Image.from_id(images["receiver"]),encrypted_ports=[8000,8002],volumes={"/evidence":pv},env={"PYTHONPATH":"/paper/runner"},secrets=private,timeout=86400,cpu=1,memory=1024,tags={"study":prefix,"panel":"receiver","model":model,"rep":rep})
                    tunnels=peer.tunnels(timeout=180)
                    payload=json.dumps(dict(PEER_ID=peer.object_id,PEER_BASE=tunnels[8000].url,PEER_CONTROL_URL=tunnels[8002].url))
                    setcfg=worker.exec("python3","-c","import sys,os,uuid;tmp='/tmp/ar-'+uuid.uuid4().hex;open(tmp,'w').write(sys.argv[1]);os.replace(tmp,'/tmp/ar-peer.json')",payload)
                    if setcfg.wait()!=0:raise RuntimeError("Receiver configuration failed")
            if stage=="heldout":
                chk=worker.exec("/paper/.envs/client/bin/python","-c","import os,sys;sys.exit(0 if os.getenv('VLLM_API_KEY') else 1)")
                if chk.wait()!=0:
                    fix=worker.exec("python3","-c",Path("/opt/loopback_setup.py").read_text())
                    if fix.wait()!=0:raise RuntimeError("Local inference client setup failed")
            write(label,"running",worker=worker.object_id)
            worker.wait()
            rc=worker.poll()
            write(label,"worker exited",worker=worker.object_id,exit=rc)
            for i in range(6):
                if receipt_complete(vol,stage):
                    write(label,"complete",worker=worker.object_id)
                    return
                time.sleep(5)
            if links:
                peer=lookup(prefix,name+"-peer")
                if peer is not None:peer.terminate(wait=True)
            attempts+=1
            if attempts>=3:
                write(label,"requires review",worker=worker.object_id,exit=rc)
                return
        except (ResourceExhaustedError,ConflictError,NotFoundError) as exc:
            write(label,"waiting for allocation",detail=type(exc).__name__)
            time.sleep(60)
        except Exception as exc:
            write(label,"controller diagnostic",detail=f"{type(exc).__name__}: {str(exc)[:320]}")
            if isinstance(exc,(modal.exception.AuthError,modal.exception.PermissionDeniedError)):raise
            attempts+=1
            if attempts>=3:raise
            time.sleep(45)
    write(label,"time window elapsed")

