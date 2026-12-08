"""Observe only this campaign and export its current provider status."""
import asyncio
import concurrent.futures
import datetime
import json
import re
import uuid
from pathlib import Path
import modal
from modal.client import _Client
from modal._utils.async_utils import synchronizer
from modal_proto import api_pb2 as p
NAME="agentroute-paper-a100-dec01"
registry=Path(__file__).resolve().parents[2]/"outputs/agentroute_modal_a100"
def record(path, row):
    tmp=path.with_suffix("."+uuid.uuid4().hex+".writing")
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(path)
def scrub(msg):
    return re.sub(r"https?://[^\s'\"]+","[url]",str(msg))
def inventory():
    try:app_id=modal.App.lookup(NAME).app_id
    except modal.exception.NotFoundError:
        # The workspace may stop its named app when a billing limit is reached.
        app_id="ap-fDJfj1jTA7hcxA7PFLNJVu"
    @synchronizer.create_blocking
    async def get():
        client=await _Client.from_env()
        r=await client._stub.SandboxList(p.SandboxListRequest(app_id=app_id,include_finished=True))
        return [dict(name=i.name,id=i.id,created=i.created_at,image=i.image_id,task=i.task_info.id,started=i.task_info.started_at,finished=i.task_info.finished_at,provider_status=p.GenericResult.GenericStatus.Name(i.task_info.result.status),gpu=i.task_info.gpu_type) for i in r.sandboxes if i.name.startswith(NAME+"-")]
    return get()
def volume_state(r):
    label=r["name"].removeprefix(NAME+"-")
    if label.endswith("-peer") or not r["started"]:return r
    v=modal.Volume.from_name(r["name"])
    try:r["checkpoint"]=json.loads(b"".join(v.read_file("provider/LATEST.json")))
    except (FileNotFoundError,modal.exception.NotFoundError):return r
    model=r["checkpoint"]["model"]
    stages=["e3","e5"] if label.startswith("quality-") else [r["checkpoint"]["stage"]]
    counts={}
    for stage in stages:
        try:counts[stage]=sum(1 for f in v.iterdir(f"runs/{model}/{stage}/accepted") if f.path.endswith(".json"))
        except modal.exception.NotFoundError:counts[stage]=0
    r["receipts"]=counts
    if label.startswith("transport-"):
        for entry in v.iterdir("runs/shared/transport/attempts",recursive=False):
            try:cal=json.loads(b"".join(v.read_file(entry.path+"/validation.json")))
            except modal.exception.NotFoundError:continue
            r["calibration"]={k:cal[k] for k in ("added_ms","upload_mbit_s","passed")}
    paths=list(v.iterdir("provider"))
    failures=[p.path for p in paths if p.path.endswith("/failure.json")]
    if failures:
        r["failure"]=scrub(b"".join(v.read_file(sorted(failures)[-1])).decode())[-2200:]
    if r["checkpoint"].get("stage")=="failed" or failures:
        logs=[p for p in paths if p.path.endswith(".log")]
        if logs:
            target=sorted(logs,key=lambda e:e.path)[-1]
            log=b"".join(v.read_file(target.path)).decode(errors="replace")
            r["log_tail"]=scrub(log.replace("\r","\n"))[-1800:]
    return r
def main():
    attempts=inventory()
    newest={}
    for row in sorted(attempts,key=lambda r:r["created"]):newest[row["name"]]=row
    rows=list(newest.values())
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        futures={pool.submit(volume_state,r):r for r in rows}
        for f,r in futures.items():
            try:f.result()
            except Exception as exc:r["observation_error"]=scrub(exc)
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
    record(registry/"STATUS.json",dict(utc=stamp,workers=rows,previous=[r for r in attempts if newest[r["name"]]["id"]!=r["id"]]))
    for r in sorted(rows,key=lambda r:r["name"]):
        ck=r.get("checkpoint",{})
        print(r["name"].removeprefix(NAME+"-"),"exited" if r["finished"] else "allocated" if r["started"] else "queued",r["provider_status"],ck.get("status",ck.get("stage","")),r.get("receipts",""),r.get("calibration",""),r.get("failure","")[-320:],r.get("observation_error",""))
        if r.get("log_tail"):print(r["log_tail"][-560:])
if __name__=="__main__":main()

