"""Record terminal provider state and enumerate the evidence volumes for export."""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json

import modal
from modal.client import _Client
from modal_proto import api_pb2

from base_images import APP, LOCAL, RESOURCE_DIR, RESULTS_DIR, WORKSPACE
from measurement_limit import admission_folder, digest, execution_plan, read
from submit import write


async def provider_state(ids):
    client = await _Client.from_env()
    token = await client._stub.TokenInfoGet(api_pb2.TokenInfoGetRequest())
    if token.workspace_name != WORKSPACE:
        raise ValueError("The configured account differs from the evidence workspace")
    listed = await client._stub.AppList(api_pb2.AppListRequest(environment_name="main"))
    states = {a.app_id:api_pb2.AppState.Name(a.state) for a in listed.apps}
    apps, boxes = {}, []
    for role, app_id in ids.items():
        tasks = await client._stub.TaskList(api_pb2.TaskListRequest(app_id=app_id))
        inventory = await client._stub.SandboxList(api_pb2.SandboxListRequest(app_id=app_id,include_finished=True))
        apps[role] = {"id":app_id,"state":states.get(app_id,"absent"),"active_tasks":len(tasks.tasks)}
        for sandbox in inventory.sandboxes:
            task = sandbox.task_info
            boxes.append(dict(id=sandbox.id,name=sandbox.name,app_id=app_id,gpu=task.gpu_type,
                              started=task.started_at,ended=task.finished_at,status=int(task.result.status),
                              reason=task.result.exception))
    return apps, boxes


def volume_files(name):
    volume = modal.Volume.from_name(name)
    try:
        entries = [(f.path,f.size,int(f.mtime)) for f in volume.iterdir("/") if f.type.name=="FILE"]
    except (FileNotFoundError,modal.exception.NotFoundError):
        entries = []
    return name, sorted(entries)


def main():
    scope = execution_plan(LOCAL)
    plan = read(scope)
    registry = admission_folder(LOCAL,scope)
    progress = read(registry/"progress.json")
    ids = read(RESOURCE_DIR/"app-ids.json")
    if ids["experiment"] != read(RESOURCE_DIR/"launch.json")["app_id"]:
        raise ValueError("Incorrect study app")
    apps, boxes = asyncio.run(provider_state(ids))
    active = [s["id"] for s in boxes if not s["ended"] and not s["status"]]
    if active or any(a["active_tasks"] or a["state"] not in ("APP_STATE_STOPPED","absent") for a in apps.values()):
        raise RuntimeError("Wait for shutdown of the study apps before sealing the evidence")
    names = {APP+"-control",APP+"-recovery-log"}
    for label,spec in plan["jobs"].items():
        names.add(APP+"-"+label)
        if spec["kind"] in ("transport","live","e4"):
            names.add(APP+"-"+label+"-peer")
    with ThreadPoolExecutor(8) as pool:
        volumes = dict(pool.map(volume_files,sorted(names)))
    utc = datetime.now(timezone.utc).isoformat()
    out = RESULTS_DIR
    out.mkdir(exist_ok=True,parents=True)
    write(out/"volume-inventory.json",dict(utc=utc,workspace=WORKSPACE,scope_sha256=digest(scope),volumes=volumes))
    write(out/"resource-state.json",dict(checked_utc=utc,workspace=WORKSPACE,apps=apps,
                                         active_or_allocating_sandboxes=active,sandboxes=boxes))
    reasons = Counter(s["reason"] for s in boxes if s["reason"])
    write(out/"provider-cause.json",dict(checked_utc=utc,termination_reasons=reasons,
                                         receipt_checkpoint=progress["utc"],saved=progress["accepted"]))
    print("Recorded",len(volumes),"evidence volumes and",len(boxes),"sandbox records.")


if __name__ == "__main__":
    main()
