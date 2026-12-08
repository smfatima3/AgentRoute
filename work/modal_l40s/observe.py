"""Take a read-only snapshot of provider state and committed receipt keys."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import time

import modal
from modal.client import _Client
from modal._utils.async_utils import synchronizer
from modal_proto import api_pb2

from base_images import APP, LOCAL
from measurement_limit import admission_folder, execution_plan, prior_run_checkpoints
from submit import write

def read(path):
    return json.loads(path.read_bytes())

def utc():
    return datetime.now(timezone.utc)

@synchronizer.create_blocking
async def inventory(app_id):
    client = await _Client.from_env()
    response = await client._stub.SandboxList(api_pb2.SandboxListRequest(
        app_id=app_id, include_finished=True))
    rows = []
    for sandbox in response.sandboxes:
        info = sandbox.task_info
        rows.append(dict(name=sandbox.name, id=sandbox.id, started=info.started_at,
                         ended=info.finished_at, status=int(info.result.status),
                         gpu=info.gpu_type))
    return rows

def list_keys(volume, base):
    try:
        return {entry.path[len(base):-5] for entry in volume.iterdir(base)
                if entry.path.startswith(base) and entry.path.endswith(".json")}
    except (modal.exception.NotFoundError, FileNotFoundError):
        return set()

def inspect(item):
    label, spec, registry = item
    entry = registry / "jobs" / (label + ".json")
    if not entry.is_file():
        empty = {stage: [] for stage in spec["targets"]}
        return label, dict(model=spec["model"], accepted=empty, reference={},
                           supervisor=[], call=None)
    volume = modal.Volume.from_name(APP + "-" + label)
    found = {}
    extra = {}
    for stage, primary in spec["targets"].items():
        base = f"runs/{spec['model']}/{stage}/accepted/"
        keys = list_keys(volume, base)
        references = set(spec["reference_only"].get(stage, []))
        previous = set(spec.get("accepted_at_cutoff", {}).get(stage, []))
        unexpected = keys - set(primary) - references - previous
        if unexpected:
            raise ValueError(f"{label}/{stage} has {len(unexpected)} unplanned receipts")
        found[stage] = sorted(keys.intersection(primary))
        extra[stage] = sorted(keys.intersection(references))
    registration = read(entry)
    graph = modal.FunctionCall.from_id(registration["call"]).get_call_graph()
    statuses = [row.status.name for row in graph]
    return label, dict(model=spec["model"], accepted=found, reference=extra,
                       supervisor=statuses, call=registration["call"], app_id=registration.get("app_id"))

def main():
    begin = utc()
    scope = execution_plan(LOCAL)
    plan = read(scope)
    registry = admission_folder(LOCAL, scope)
    limit = read(LOCAL / "MEASUREMENT_LIMIT.json")
    old = read(LOCAL / "prior-keys.json")
    with ThreadPoolExecutor(8) as pool:
        shards = dict(pool.map(inspect, ((k, v, registry) for k, v in plan["jobs"].items())))
    app_ids = {s.get("app_id") for s in shards.values() if s["call"]}
    if None in app_ids:
        app_ids.remove(None)
        app_ids.add(read(LOCAL / "initial-allocations.json")["app_id"])
    resources = [row for app_id in app_ids for row in inventory(app_id)]
    counts = defaultdict(Counter)
    seen = set()
    def add(stage, model, keys, cohort):
        for key in keys:
            identity = (stage, model, key)
            if identity in seen:
                raise ValueError(f"Duplicate evidence for {identity}")
            seen.add(identity)
        counts[stage][cohort] += len(keys)
    for shard in old["shards"].values():
        for stage, keys in shard["stages"].items():
            add(stage, shard["model"], keys, "previous")
    if scope.name != "PLAN.json":
        for shard in read(LOCAL / limit["cutoff_keys"])["shards"].values():
            for stage, keys in shard["accepted"].items():
                add(stage, shard["model"], keys, "previous")
    for _, _, snapshot in prior_run_checkpoints(LOCAL, scope):
        for shard in read(snapshot)["shards"].values():
            for stage, keys in shard["accepted"].items():
                add(stage, shard["model"], keys, "previous")
    if len(seen) != plan["previous"]:
        raise ValueError("Saved measurements differ from the scope baseline")
    for label, shard in shards.items():
        for stage, keys in shard["accepted"].items():
            add(stage, shard["model"], keys, "new")
    for stage, row in counts.items():
        row["planned"] = row["previous"] + sum(len(j["targets"].get(stage, [])) for j in plan["jobs"].values())
        row["accepted"] = row["previous"] + row["new"]
    end = utc()
    accepted = len(seen)
    ceiling = limit["maximum_total"]
    if sum(r["planned"] for r in counts.values()) != plan["expected"]:
        raise ValueError("Panel totals differ from the frozen plan")
    result = dict(started=begin.isoformat(), utc=end.isoformat(), expected=plan["expected"],
                  accepted=accepted, remaining=plan["expected"] - accepted,
                  new=accepted - plan["previous"], panels=counts, shards=shards,
                  resources=resources, provider_checked=bool(app_ids), maximum_total=ceiling,
                  remaining_to_limit=ceiling-accepted)
    if os.getenv("AR_SAVE_CHECKPOINTS","1") != "0":
        out = registry / "checkpoints"
        out.mkdir(parents=True, exist_ok=True)
        write(out / (end.strftime("%Y%m%dT%H%M%SZ") + ".json"), result)
    if os.getenv("AR_SAVE_CHECKPOINTS","1") != "0" or os.getenv("AR_EXPORT_RESULTS") == "1":
        write(registry / "progress.json", result)
    print(end.isoformat(), "unique", accepted, "/", ceiling, "new", result["new"])
    print({s: (c["accepted"], c["planned"]) for s, c in counts.items()})
    print("supervisors", dict(Counter(v for s in shards.values() for v in s["supervisor"])))
    print("non-success terminal supervisors", {k:s["supervisor"] for k,s in shards.items()
          if any(v not in ("PENDING","SUCCESS") for v in s["supervisor"])})
    print("closed sandboxes", [(r["name"].removeprefix(APP+"-"),r["status"])
                              for r in resources if r["ended"]])
    print("active senders", [r["name"].removeprefix(APP+"-") for r in resources
                            if r["started"] and not r["ended"] and not r["name"].endswith("-peer")])
if __name__ == "__main__":
    main()

