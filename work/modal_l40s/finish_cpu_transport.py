"""Run only the three remaining matched transport pairs within a gross usage ceiling."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import secrets
import time

import modal
from google.protobuf.empty_pb2 import Empty
from google.protobuf.timestamp_pb2 import Timestamp
from modal.client import _Client
from modal._utils.async_utils import synchronizer
from modal_proto import api_pb2

from base_images import APP, LOCAL, RESOURCE_DIR, WORKSPACE
from measurement_limit import digest, execution_plan, read
from observe import inventory
from submit import write

LIMIT = Decimal("33")
TIMEOUT = 9000
MARGIN = Decimal("0.20")
OUT = RESOURCE_DIR/"transport-only"
LABELS = [f"transport-{i}-w01" for i in range(3)]
CPU = {"sender": 1.0, "receiver": 0.5}
MEMORY = {"sender": 1024, "receiver": 768}


@synchronizer.create_blocking
async def billing():
    client = await _Client.from_env()
    if (await client._stub.WorkspaceNameLookup(Empty())).username != WORKSPACE:
        raise ValueError("Incorrect workspace")
    start = Timestamp()
    start.FromDatetime(datetime.now(timezone.utc).replace(day=1,hour=0,minute=0,second=0,microsecond=0))
    summary = await client._stub.WorkspaceBillingSummary(api_pb2.WorkspaceBillingSummaryRequest(start_timestamp=start))
    rates = (await client._stub.WorkspaceBillingRates(api_pb2.WorkspaceBillingRatesRequest())).rates
    hourly = Decimal(rates["cpu_hour_cost_sandbox"]) * Decimal("1.5") + Decimal(rates["mem_gib_hour_cost_sandbox"]) * Decimal("1.75")
    return Decimal(summary.metered_cost), hourly


def run_pair(label, app, images):
    pair = modal.Secret.from_dict({k:secrets.token_hex(32) for k in ("PEER_DATA","PEER_ADMIN")})
    base=APP+"-"+label
    name=base+"-budget33"
    options=dict(app=app,region="us-east",timeout=TIMEOUT,secrets=[pair])
    peer=sender=None
    record=dict(label=label,region="us-east",cpu_cores=CPU,memory_mib=MEMORY,timeout_seconds=TIMEOUT)
    file=OUT/(label+".json")
    try:
        peer=modal.Sandbox.create("python3","-u","/paper/runner/net_peer.py",name=name+"-peer",
            image=images["peer"],runtime="vm",cpu=(CPU["receiver"],CPU["receiver"]),
            memory=(MEMORY["receiver"],MEMORY["receiver"]),volumes={"/evidence":modal.Volume.from_name(base+"-peer")},
            env={"PYTHONPATH":"/paper/runner"},encrypted_ports=[8000,8002],
            tags={"campaign":APP,"panel":"receiver","label":label},**options)
        record["receiver"]=peer.object_id
        write(file,record)
        tunnels=peer.tunnels(timeout=120)
        env=dict(AGENTROUTE_RESULTS="/evidence",PYTHONPATH="/paper/runner:/paper/study",PYTHONUNBUFFERED="1",
                 AR_SAVE_CHECKPOINTS="0",AR_LABEL=label,PEER_ID=peer.object_id,
                 PEER_BASE=tunnels[8000].url,PEER_CONTROL_URL=tunnels[8002].url)
        sender=modal.Sandbox.create("python3","-u","/paper/runner/run_worker.py",name=name,image=images["cpu"],
            cpu=(CPU["sender"],CPU["sender"]),memory=(MEMORY["sender"],MEMORY["sender"]),
            env=env,volumes={"/evidence":modal.Volume.from_name(base)},
            tags={"campaign":APP,"panel":"transport","label":label},**options)
        record.update(sender=sender.object_id,started_utc=datetime.now(timezone.utc).isoformat())
        write(file,record)
        print("CPU pair allocated",label,sender.object_id,peer.object_id,flush=True)
        sender.wait()
        record["sender_exit"]=sender.poll()
        return record["sender_exit"]
    finally:
        for box in (sender,peer):
            if box is not None and box.poll() is None:
                box.terminate(wait=True)
        record["ended_utc"]=datetime.now(timezone.utc).isoformat()
        write(file,record)


def main():
    if (RESOURCE_DIR/"TRANSPORT_CLOSED.json").is_file():
        raise SystemExit("Physical transport collection is closed.")
    scope=execution_plan(LOCAL)
    jobs=read(scope)["jobs"]
    if any(jobs[l]["kind"]!="transport" or len(jobs[l]["targets"]["transport"])!=2 for l in LABELS):
        raise ValueError("Expected three frozen transport pairs")
    app=modal.App.lookup(APP)
    if app.app_id!=read(RESOURCE_DIR/"app-ids.json")["experiment"]:
        raise ValueError("App identity changed")
    if any(not b["ended"] and not b["status"] for b in inventory(app.app_id)):
        raise ValueError("The campaign already has active sandboxes")
    for label in LABELS:
        vol=modal.Volume.from_name(APP+"-"+label)
        try:
            if any(f.path.endswith(".json") for f in vol.iterdir("runs/shared/transport/accepted/")):
                raise ValueError("A remaining pair already has receipts: "+label)
        except (FileNotFoundError,modal.exception.NotFoundError):
            pass
    spent,hourly=billing()
    maximum=3*hourly*Decimal(TIMEOUT)/3600
    if spent+maximum+MARGIN>LIMIT:
        raise RuntimeError(f"Insufficient gross budget: {spent} + {maximum} compute + {MARGIN} reserve")
    cpu=read(RESOURCE_DIR/"cpu-worker.json")
    assert cpu["plan_sha256"]==digest(scope)
    images=dict(cpu=modal.Image.from_id(cpu["image"]),peer=modal.Image.from_id(read(RESOURCE_DIR/"peer-base.json")["image"]))
    OUT.mkdir(exist_ok=True)
    with (OUT/"admission.json").open("x",encoding="utf-8") as stream:
        import json
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),gross_start=str(spent),
                  cap_usd=str(LIMIT),compute_bound_usd=str(maximum),reserve_usd=str(MARGIN),
                  labels=LABELS,plan_sha256=digest(scope),cpu=CPU,memory_mib=MEMORY),stream,indent=2)
    print("Gross usage",spent,"maximum additional compute",maximum,"ceiling",LIMIT,flush=True)
    with ThreadPoolExecutor(3) as pool:
        runs=[pool.submit(run_pair,label,app,images) for label in LABELS]
        while not all(run.done() for run in runs):
            time.sleep(60)
            try:
                current,_=billing()
            except Exception as exc:
                print("Billing refresh failed",type(exc).__name__,flush=True)
                continue
            if current>=LIMIT-Decimal("0.06"):
                for label in LABELS:
                    file=OUT/(label+".json")
                    for name in ("sender","receiver"):
                        ident=read(file).get(name) if file.is_file() else None
                        if ident:
                            box=modal.Sandbox.from_id(ident)
                            if box.poll() is None:box.terminate(wait=True)
                break
        results=[run.result() for run in runs]
    print("CPU sender exit codes",results,flush=True)
    if any(results):raise SystemExit(1)


if __name__=="__main__":
    main()
