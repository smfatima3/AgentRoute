"""Windows physical sender and dedicated Modal CPU receiver for the six pending cases."""
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time
import types
import uuid

import modal
import psutil

from base_images import APP, BUNDLE, LOCAL, RESOURCE_DIR
from finish_cpu_transport import billing
from measurement_limit import execution_plan, read
from submit import write

FOLDER = RESOURCE_DIR/"local-sender"
PEER_APP = "agentroute-local-transport-dec08"
LIMIT = Decimal("33")
SECONDS = 9000


def windows_node():
    source=(BUNDLE/"study/physical_node.py").read_text(encoding="utf-8")
    def flush_case(out):
        for file in Path(out).iterdir():
            if file.is_file() and file.suffix in (".json",".jsonl"):
                with file.open("r+b") as stream:
                    os.fsync(stream.fileno())
    replacements=[(",random,resource,socket",",random,socket",1),
                  ("resource.getrusage(resource.RUSAGE_SELF).ru_maxrss","peak_working_set_kib()",2),
                  ("subprocess.run(['sync',str(out)],check=True,timeout=45)","flush_case(out)",1),
                  ("subprocess.run(['sync',str(out)],check=True)","flush_case(out)",1)]
    for old,new,count in replacements:
        if source.count(old)!=count:raise ValueError("Frozen sender source changed")
        source=source.replace(old,new)
    node=types.ModuleType("physical_node")
    node.__dict__.update(peak_working_set_kib=lambda:psutil.Process().memory_info().peak_wset//1024,
                         flush_case=flush_case)
    exec(compile(source,"physical_node_windows.py","exec"),node.__dict__)
    sys.modules["physical_node"]=node
    return node


def frozen_inputs():
    hashes=read(BUNDLE/"PACKAGE_SHA256.json")
    for name in ("runner/common.py","runner/network.py","study/physical_node.py","inputs/transport_input.json"):
        if hashlib.sha256((BUNDLE/name).read_bytes()).hexdigest()!=hashes[name]:
            raise ValueError("Frozen file differs: "+name)
    layout=read(execution_plan(LOCAL))
    return [set(layout["jobs"][f"transport-{i}-w01"]["targets"]["transport"]) for i in range(3)]


def run_rep(rep,keys,image_id):
    result=FOLDER/f"rep-{rep}"
    result.mkdir(parents=True,exist_ok=True)
    os.environ["AGENTROUTE_RESULTS"]=("\\\\?\\" if os.name=="nt" else "")+str(result.resolve())
    sys.path.insert(0,str(BUNDLE/"runner"))
    sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"modal_a100"))
    import common,network
    from panel_worker import TunnelPeer
    node=windows_node()
    print("Local measurement preflight",rep,"peak working set KiB",node.peak_working_set_kib(),flush=True)
    # Each repetition runs in its own local process. Keep the frozen case ordering.
    network.done=lambda s,m,k:k not in keys or common.done(s,m,k)
    if all(common.done("transport","shared",k) for k in keys):return
    token=secrets.token_hex(32);admin=secrets.token_hex(32)
    name=PEER_APP+f"-r{rep}"
    app=modal.App.lookup(PEER_APP,create_if_missing=True)
    peer=None
    history=result/"allocations"
    history.mkdir(exist_ok=True)
    allocation=result/"allocation.json"
    if allocation.is_file():
        old=read(allocation)
        if not old.get("closed_utc"):
            raise RuntimeError("An earlier receiver allocation is still open")
        if old.get("receiver"):
            write(history/(old["receiver"]+".json"),old)
    record=dict(repetition=rep,keys=sorted(keys),sender="local Windows PC",peer_region_request="us-east",
                receiver_max_cores=0.5,receiver_max_mib=768,timeout_seconds=SECONDS,
                transport="Windows to Modal via TLS",utc=datetime.now(timezone.utc).isoformat())
    try:
        peer=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",app=app,name=name,
            region="us-east",runtime="vm",image=modal.Image.from_id(image_id),cpu=(0.5,0.5),memory=(768,768),
            timeout=SECONDS,env={"PYTHONPATH":"/paper/runner"},encrypted_ports=[8000,8002],
            secrets=[modal.Secret.from_dict({"PEER_DATA":token,"PEER_ADMIN":admin})],
            volumes={"/evidence":modal.Volume.from_name(name,create_if_missing=True,version=2)},
            tags={"campaign":PEER_APP,"panel":"receiver","rep":str(rep)})
        record.update(receiver=peer.object_id,app_id=app.app_id)
        write(result/"allocation.json",record)
        tunnels=peer.tunnels(timeout=100)
        os.environ.update(PEER_ID=peer.object_id,PEER_BASE=tunnels[8000].url,
                          PEER_CONTROL_URL=tunnels[8002].url,PEER_DATA=token,PEER_ADMIN=admin)
        link=TunnelPeer()
        identity=link.ready()
        record["actual_receiver_region"]=identity.get("region")
        write(result/"allocation.json",record)
        print("Receiver ready for local sender",rep,peer.object_id,flush=True)
        network.transport(link,rep)
        for k in keys:
            common.verify_receipt(common.accepted("transport","shared",k),deep=True)
        record["accepted_keys"]=sorted(keys)
    except Exception as exc:
        import re
        record["error"]=re.sub(r"https?://[^\s'\"\)]+","[receiver endpoint]",str(exc))[:480]
        print("Pair failed",rep,type(exc).__name__,record["error"],flush=True)
        raise
    finally:
        if peer is not None:
            if peer.poll() is None:peer.terminate(wait=True)
            record["receiver_exit"]=peer.poll()
        record["closed_utc"]=datetime.now(timezone.utc).isoformat()
        write(result/"allocation.json",record)
        write(history/((record.get("receiver") or uuid.uuid4().hex)+".json"),record)


def main():
    import subprocess
    if (RESOURCE_DIR/"TRANSPORT_CLOSED.json").is_file() and sys.argv[1:]!=["--check"]:
        raise SystemExit("Physical transport collection is closed.")
    keys=frozen_inputs()
    if len(set.union(*keys))!=6 or any(len(x)!=2 for x in keys):raise ValueError("Incorrect six-case roster")
    if sys.argv[1:]==["--check"]:
        node=windows_node()
        print("Frozen 6-case roster verified. Native Windows sender ready.",node.peak_working_set_kib())
        return
    if sys.argv[1:]:
        rep=int(sys.argv[1])
        run_rep(rep,keys[rep],read(RESOURCE_DIR/"peer-base.json")["image"])
        return
    FOLDER.mkdir(parents=True,exist_ok=True)
    launch=FOLDER/"launch.json"
    if launch.exists():
        if read(launch)["frozen_case_ids"]!=[sorted(i) for i in keys]:raise ValueError("Study scope changed")
    else:
        write(launch,dict(utc=datetime.now(timezone.utc).isoformat(),budget_usd=33,
                          sender="Windows PC",frozen_case_ids=[sorted(i) for i in keys]))
    for rep in range(3):
        spent,_=billing()
        # Receiver upper rates verified at admission. Reserve room for capture transfer.
        bound=(Decimal("0.5")*Decimal("0.1419")+Decimal("0.75")*Decimal("0.024"))*SECONDS/3600
        if spent+bound+Decimal("0.12")>LIMIT:raise RuntimeError(f"Insufficient budget at {spent} USD")
        print("Starting repetition",rep,"gross metered",spent,"max receiver compute",bound,flush=True)
        proc=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),str(rep)],check=False)
        if proc.returncode:raise SystemExit(proc.returncode)
    print("All six hybrid physical measurements verified locally.",flush=True)


if __name__=="__main__":
    main()
