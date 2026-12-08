"""Observe receipts, preserve interrupted work, and repair confirmed resource failures."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time
import uuid

import modal
from service import ENV, NAME, PEER_WAIT
from modal.client import _Client
from modal._utils.async_utils import synchronizer
from modal_proto import api_pb2

PREFIX = NAME + "-"
SCOPE = Path("/campaign/PLAN.json").read_bytes()
OUT = Path("/audit")/"scopes"/hashlib.sha256(SCOPE).hexdigest()
PLAN = json.loads(SCOPE)
JOBS = PLAN["jobs"]
IMAGES = json.loads(os.environ["AR_IMAGES"])

def now():
    return datetime.now(timezone.utc).isoformat()

def persist(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex+".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True))
    tmp.replace(path)

def load(path):
    return json.loads(path.read_bytes()) if path.exists() else {}

def record(history,label,event,**details):
    row=dict(utc=now(),event=event,**details)
    base=OUT/"repairs"/label
    persist(base/(str(time.time_ns())+".json"),row)
    persist(base/"LATEST.json",row)
    history.commit()
    print(label,event,flush=True)

def clean(message):
    return re.sub(r"https?://[^\s'\"<>]+","[URL]",str(message))[:400]

@synchronizer.create_blocking
async def inventory(app_id):
    client = await _Client.from_env()
    r = await client._stub.SandboxList(api_pb2.SandboxListRequest(app_id=app_id,include_finished=True))
    return {x.id:dict(name=x.name,id=x.id,active=not bool(x.task_info.finished_at) and not int(x.task_info.result.status),
                      status=int(x.task_info.result.status),started=x.task_info.started_at,ended=x.task_info.finished_at)
            for x in r.sandboxes}

def current(resources,name):
    return next((r for r in resources.values() if r["name"]==name and r["active"]),None)

def remote_json(volume,key):
    try:return json.loads(b"".join(volume.read_file(key)))
    except (modal.exception.NotFoundError,FileNotFoundError):return {}

def measure(item):
    label,spec,call=item
    vol=modal.Volume.from_name(PREFIX+label)
    found={}
    for stage,keys in spec["targets"].items():
        path=f"runs/{spec['model']}/{stage}/accepted/"
        try:
            present={p.path[len(path):-5] for p in vol.iterdir(path) if p.path.startswith(path) and p.path.endswith(".json")}
        except (modal.exception.NotFoundError,FileNotFoundError):
            present=set()
        prior=set(spec.get("accepted_at_cutoff",{}).get(stage,[]))
        if present-set(keys)-set(spec["reference_only"].get(stage,[]))-prior:
            raise ValueError("Unplanned receipt in "+label)
        found[stage]=len(present.intersection(keys))
    graph=modal.FunctionCall.from_id(call).get_call_graph()
    status=[r.status.name for r in graph]
    return label,dict(accepted=found,call=status,call_id=call,
                      planned={s:len(t) for s,t in spec["targets"].items()})

def connected_peer(sender):
    process=sender.exec("python3","-c",
        "import json;from pathlib import Path;p=Path('/tmp/agentroute-link.json');print(json.loads(p.read_bytes())['PEER_ID'] if p.is_file() else '')",timeout=20)
    data=process.stdout.read().strip()
    if process.wait()!=0:raise RuntimeError("Cannot read worker link")
    if data and not re.fullmatch(r"sb-[A-Za-z0-9]+",data):raise ValueError("Invalid receiver identity")
    return data

def end_broken_sender(history,label,sender,receiver):
    # The receiver must have a terminal provider record and be the one this process uses.
    if connected_peer(sender)!=receiver["id"] or receiver["active"]:
        raise ValueError("Receiver identity changed")
    marker={"utc":now(),"event":"receiver terminated during attempt","worker":sender.object_id,
            "receiver":receiver["id"],"receiver_ended":receiver["ended"],"receiver_status":receiver["status"]}
    script="""import json,os,sys,subprocess,time
from pathlib import Path
p=Path('/evidence/provider/recovery');p.mkdir(parents=True,exist_ok=True)
f=p/(str(time.time_ns())+'.json')
f.write_text(sys.argv[1]);subprocess.run(['sync','/evidence'],check=True)
print(f.relative_to('/evidence').as_posix())"""
    p=sender.exec("python3","-c",script,json.dumps(marker),timeout=135)
    location=p.stdout.read().strip()
    if p.wait()!=0 or not location.startswith("provider/recovery/"):
        raise RuntimeError("Could not checkpoint interrupted transport")
    volume=modal.Volume.from_name(PREFIX+label)
    for _ in range(8):
        if remote_json(volume,location)==marker:break
        time.sleep(2)
    else:raise RuntimeError("Interrupted-attempt checkpoint not yet visible")
    record(history,label,"preserved interrupted sender",**{k:marker[k] for k in ("worker","receiver","receiver_status")},checkpoint=location)
    sender.terminate(wait=True)

def ensure_pair(history,app,label,spec,sender,peerrow,private):
    peer_name=PREFIX+label+"-peer"
    if peerrow:
        peer=modal.Sandbox.from_id(peerrow["id"])
    else:
        volume=modal.Volume.from_name(peer_name,create_if_missing=True,version=2)
        peer=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",app=app,name=peer_name,
            image=modal.Image.from_id(IMAGES["peer"]),runtime="vm",region="us-east",cpu=1,memory=1024,
            timeout=86400,secrets=private,env={"PYTHONPATH":"/paper/runner"},volumes={"/evidence":volume},
            encrypted_ports=[8000,8002],tags={"campaign":NAME,"panel":"receiver","label":label})
    tunnels=peer.tunnels(timeout=150)
    link=dict(PEER_ID=peer.object_id,PEER_BASE=tunnels[8000].url,PEER_CONTROL_URL=tunnels[8002].url)
    script="""import json,sys,os
from pathlib import Path
p=Path('/tmp/agentroute-link.json')
if p.exists():
    assert json.loads(p.read_bytes())['PEER_ID']==json.loads(sys.argv[1])['PEER_ID']
else:
    tmp=p.with_suffix('.tmp');tmp.write_text(sys.argv[1]);os.replace(tmp,p)"""
    if sender.exec("python3","-c",script,json.dumps(link),timeout=30).wait()!=0:
        raise RuntimeError("Failed to connect replacement pair")
    record(history,label,"paired",worker=sender.object_id,receiver=peer.object_id)

def admit(history,app,label,spec,resources,sender=None):
    kind=spec["kind"];name=PREFIX+label
    network=kind in ("live","e4","transport")
    opts={};private=[]
    mounts={"/evidence":modal.Volume.from_name(name,create_if_missing=True,version=2)}
    if kind!="transport":
        opts["gpu"]="L40S"
        mounts["/cache"]=modal.Volume.from_name(NAME+"-weights-"+spec["model"].lower())
    if network:
        opts["region"]="us-east"
        keys={k:hmac.new(os.environ["AR_PAIR_ROOT"].encode(),(label+"/"+k).encode(),hashlib.sha256).hexdigest()
              for k in ("PEER_DATA","PEER_ADMIN")}
        private=[modal.Secret.from_dict(keys)]
    if sender is None:
        args=["python3","-u","-c",PEER_WAIT] if network else ["python3","-u","/paper/runner/run_worker.py"]
        image="transport" if kind=="transport" else ("heldout" if kind=="heldout" else "inference")
        sender=modal.Sandbox.create(*args,app=app,name=name,image=modal.Image.from_id(IMAGES[image]),
            volumes=mounts,env=dict(ENV,AR_LABEL=label),secrets=private,
            cpu=2 if kind=="transport" else 4,memory=4096 if kind=="transport" else 49152,timeout=86400,
            tags={"campaign":NAME,"panel":kind,"label":label,"model":spec["model"]},**opts)
        record(history,label,"admitted",worker=sender.object_id,model=spec["model"])
    if network:
        ensure_pair(history,app,label,spec,sender,current(resources,name+"-peer"),private)
    return sender

def repair(history,app,label,row,resources):
    name=PREFIX+label;spec=JOBS[label]
    marker=OUT/"managed"/(label+".json")
    managed=marker.exists()
    failed=any(s in ("FAILURE","TERMINATED","TIMEOUT","INIT_FAILURE") for s in row["call"])
    if not(managed or failed) or row["accepted"]==row["planned"]:return
    active=current(resources,name)
    is_network=spec["kind"] in ("live","e4","transport")
    if active:
        if not is_network or not active["started"]:return
        sender=modal.Sandbox.from_id(active["id"])
        key=connected_peer(sender)
        if not key:
            if managed:admit(history,app,label,spec,resources,sender)
            return
        receiver=resources.get(key)
        if not receiver or receiver["active"]:return
        if receiver["name"]!=name+"-peer":raise ValueError("Peer does not belong to this shard")
        # A receiver exits just before a normally completing sender. Let it finalize.
        if time.time()-receiver["ended"]<90:return
    else:
        previous=sorted((r for r in resources.values() if r["name"]==name),key=lambda r:r["started"])
        if previous and previous[-1]["status"]==1 and time.time()-previous[-1]["ended"]<120:return
        if previous and previous[-1]["status"]==2:
            v=modal.Volume.from_name(name)
            errors=sorted(e.path for e in v.iterdir("provider/") if e.path.endswith("/failure.json"))
            msg=remote_json(v,errors[-1]).get("traceback","") if errors else ""
            # A reproducible model/adapter error needs diagnosis rather than repeated spending.
            if not any(x in msg for x in ("RemoteDisconnected","requests.exceptions.ConnectionError",
                                          "ReadTimeout","Connection refused","Connection reset")):
                note=OUT/"review"/(label+".json")
                if not note.exists():
                    persist(note,dict(utc=now(),failure=errors[-1] if errors else None,worker=previous[-1]["id"]))
                    record(history,label,"application error requires review",worker=previous[-1]["id"])
                return
    if not managed:
        disposition=dict(utc=now(),original_call=row["call_id"],accepted=row["accepted"])
        persist(marker,disposition);history.commit()
    if not (OUT/"cancelled"/(label+".json")).exists():
        modal.FunctionCall.from_id(row["call_id"]).cancel(terminate_containers=False)
        persist(OUT/"cancelled"/(label+".json"),dict(utc=now(),original_call=row["call_id"]));history.commit()
    if active:
        end_broken_sender(history,label,sender,receiver)
    fresh=inventory(app.app_id)
    if current(fresh,name):return
    attempts=len(list((OUT/"repairs"/label).glob("*.json")))
    if attempts>35:
        raise RuntimeError("Repeated unsuccessful recovery; inspect attempts")
    admit(history,app,label,spec,fresh)

def follow_campaign(history,until,calls):
    app=modal.App.lookup(NAME)
    last=load(OUT/"LATEST.json").get("unix",0)
    # A GPU reservation may wait for capacity. Keep the CPU transport repair and
    # the twenty-minute evidence snapshot independent of that reservation.
    repairs=ThreadPoolExecutor(max_workers=8)
    pending={}
    while time.time()<until:
        started=time.monotonic()
        resources=inventory(app.app_id)
        with ThreadPoolExecutor(7) as pool:
            measured=dict(pool.map(measure,((label,spec,calls[label]) for label,spec in JOBS.items())))
        new=sum(sum(s["accepted"].values()) for s in measured.values())
        if time.time()-last>=1180 or not last or new==PLAN["remaining"]:
            last=time.time()
            snap=dict(utc=now(),unix=last,new=new,accepted=PLAN["previous"]+new,expected=PLAN["expected"],
                      jobs=measured,resources=list(resources.values()))
            persist(OUT/"checkpoints"/(str(int(last))+".json"),snap)
            persist(OUT/"LATEST.json",snap);history.commit()
            print("checkpoint",snap["accepted"],"/",snap["expected"],flush=True)
        if new==PLAN["remaining"]:return {"complete_receipt_coverage":True,"accepted":PLAN["expected"]}
        for label,future in list(pending.items()):
            if not future.done():continue
            del pending[label]
            try:future.result()
            except Exception as exc:
                detail=clean(exc)
                error=OUT/"errors"/(label+".json")
                previous=load(error)
                if previous.get("detail")!=detail:
                    persist(error,dict(utc=now(),detail=detail,kind=type(exc).__name__));history.commit()
                    print(label,type(exc).__name__,detail,flush=True)
                if any(s in detail.lower() for s in ("spend limit","billing","out of credits","payment")):
                    record(history,label,"account blocked",detail=detail)
                    return {"account_blocked":True,"label":label,"detail":detail}
        for label,row in measured.items():
            if label not in pending:
                pending[label]=repairs.submit(repair,history,app,label,row,resources)
        time.sleep(max(5,65-(time.monotonic()-started)))
    return {"monitor_window_closed":True}

