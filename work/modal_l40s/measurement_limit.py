"""Apply the campaign-wide primary measurement ceiling before admitting a run."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3


def read(path):
    return json.loads(path.read_bytes())


def identities(shards, field):
    return {
        (stage, shard["model"], key)
        for shard in shards.values()
        for stage, keys in shard[field].items()
        for key in keys
    }


def check_scope(folder, plan, *, reserve=False):
    limit = read(folder / "MEASUREMENT_LIMIT.json")
    previous = read(folder / limit["prior_keys"])
    cutoff = read(folder / limit["cutoff_keys"])
    saved = identities(previous["shards"], "stages") | identities(cutoff["shards"], "accepted")
    ceiling = limit["maximum_total"]
    if len(saved) != cutoff["accepted"] or len(saved) != limit["accepted_at_revision"]:
        raise ValueError("The accepted measurement count differs from the cutoff receipts.")

    requested = identities(plan["jobs"], "targets") - saved
    references = identities(plan["jobs"], "reference_only")
    if references - saved - requested:
        raise ValueError("A new measurement must be included in the primary scope.")
    if len(saved) + len(requested) > ceiling:
        raise ValueError(f"Campaign limit {ceiling:,}: {len(saved):,} already saved, "
                         f"{len(requested):,} additional measurements in this plan.")
    if not reserve:
        return

    # Build and recovery may run concurrently or use different Modal profiles.
    # Reserving the union before dispatch also makes repeated submissions idempotent.
    with closing(sqlite3.connect(folder / "measurement-reservations.sqlite3", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS reserved "
                   "(stage TEXT, model TEXT, task TEXT, PRIMARY KEY(stage, model, task))")
        db.executemany("INSERT OR IGNORE INTO reserved VALUES (?, ?, ?)", sorted(requested))
        count = db.execute("SELECT COUNT(*) FROM reserved").fetchone()[0]
        if len(saved) + count > ceiling:
            raise ValueError(f"Combined admissions would exceed {ceiling:,} measurements.")


def prior_run_checkpoints(folder, path):
    """Resolve each stopped workspace's frozen receipt snapshot for this restart."""
    folder = folder.resolve()
    path = path.resolve()
    root_plan = folder / "RESUME_PLAN.json"
    history = []
    visited = set()
    while path.name in ("remaining-measurements.json", "worker-layout.json"):
        if path.name == "worker-layout.json":
            from worker_layout import build_layout
            if path in visited or path.parent.parent != folder / "workspaces":
                raise ValueError("Invalid worker layout path")
            visited.add(path)
            layout = read(path)
            source = (folder / layout["source_manifest"]).resolve()
            if (source.name != "remaining-measurements.json" or not source.is_relative_to(folder / "workspaces")
                    or digest(source) != layout["source_manifest_sha256"]
                    or build_layout(folder, source, layout["transport_workers"]) != layout):
                raise ValueError("Worker layout differs from its original measurement roster")
            path = source
            continue
        run_dir = path.parent.parent
        if (path.parent.name != "cutoff" or run_dir.parent != folder / "workspaces"
                or path in visited):
            raise ValueError("Invalid checkpoint chain")
        visited.add(path)
        plan = read(path)
        seal = read(path.with_name("checkpoint.json"))
        if (digest(path) != seal["remaining_manifest_sha256"]
                or seal.get("cohort", seal["workspace"]) != run_dir.name
                or plan["previous"] != seal["saved"] or plan["remaining"] != seal["remaining"]):
            raise ValueError("The restart manifest differs from its verified checkpoint")
        parent_hash = plan["parent_scope_sha256"]
        parents = [root_plan, *folder.glob("workspaces/*/cutoff/remaining-measurements.json"),
                   *folder.glob("workspaces/*/worker-layout.json")]
        parent = next((p for p in parents if p.is_file() and digest(p) == parent_hash), None)
        if parent is None:
            raise ValueError("The parent experiment plan is missing")
        registry = run_dir / "admissions" / parent_hash
        when = datetime.fromisoformat(plan["checkpoint_utc"]).astimezone(timezone.utc)
        stamp = when.strftime("%Y%m%dT%H%M%SZ")
        snapshot = registry / "checkpoints" / (stamp + ".json")
        progress = read(snapshot)
        parent_plan = read(parent)
        acquired = identities(progress["shards"], "accepted")
        planned = identities(parent_plan["jobs"], "targets")
        pending = identities(plan["jobs"], "targets")
        if (progress["utc"] != plan["checkpoint_utc"] or progress["accepted"] != plan["previous"]
                or parent_plan["previous"] + len(acquired) != plan["previous"]
                or plan["expected"] != parent_plan["expected"]
                or len(pending) != plan["remaining"] or not acquired <= planned
                or pending != planned - acquired or plan["previous"] + len(pending) != plan["expected"]):
            raise ValueError("Remaining measurements differ from the frozen receipts")
        history.append((run_dir.name, registry, snapshot))
        path = parent
    return list(reversed(history))


def execution_plan(folder, *, reserve=False):
    selected = os.environ.get("AGENTROUTE_RESUME_MANIFEST")
    if selected:
        path = (folder / Path(selected)).resolve()
        previous = prior_run_checkpoints(folder, path)
        if not previous:
            raise ValueError("Select the remaining-measurements.json from a verified cutoff")
        occupied = {"a100", "l40s", *(name for name, _, _ in previous)}
        if resource_folder(folder).name in occupied:
            raise ValueError("Choose an app name with a separate evidence directory")
    else:
        path = folder / "RESUME_PLAN.json"
        if not path.is_file():
            path = folder / "PLAN.json"
    plan = read(path)
    if reserve and any(j["targets"].get("transport") for j in plan["jobs"].values()):
        if any(folder.glob("workspaces/*/TRANSPORT_CLOSED.json")):
            raise ValueError("Physical transport collection is closed. Select outstanding held-out evaluations.")
    check_scope(folder, plan, reserve=reserve)
    return path


def deployment_scope(folder):
    import inspect
    import modal
    if "runtime" not in inspect.signature(modal.Sandbox.create).parameters:
        raise RuntimeError("VM receiver deployment requires a Modal SDK that supports Sandbox.create(runtime=...). "
                           "The study was run with modal==1.6.2.")
    path = execution_plan(folder)
    expected = digest(path)
    workspace = os.environ.get("AGENTROUTE_MODAL_WORKSPACE")
    resources = resource_folder(folder)
    images = {}
    for kind, filename in (("transport", "cpu-worker.json"), ("inference", "gpu-worker.json"),
                           ("heldout", "held-worker.json")):
        image = read(resources / filename)
        if workspace and image.get("workspace") != workspace:
            raise ValueError(f"{filename} was built on a different workspace.")
        if image.get("plan_sha256") != expected:
            raise ValueError(f"{filename} was not built with the current measurement scope.")
        images[kind] = image["image"]
    images["peer"] = read(resources / "peer-base.json")["image"]
    check_scope(folder, read(path), reserve=True)
    return path, images


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_folder(folder):
    workspace = os.environ.get("AGENTROUTE_MODAL_WORKSPACE")
    if os.environ.get("AGENTROUTE_RESUME_MANIFEST"):
        # A later run on the same account must not overwrite its source checkpoint.
        app = os.environ.get("AGENTROUTE_MODAL_APP")
        if not workspace or not app or not all(c.isalnum() or c in "-_" for c in app):
            raise ValueError("Set the Modal workspace and app name for the checkpoint restart")
        return folder / "workspaces" / app
    return folder / "workspaces" / workspace if workspace else folder


def admission_folder(folder, plan_path):
    workspace = os.environ.get("AGENTROUTE_MODAL_WORKSPACE")
    if workspace:
        return resource_folder(folder) / "admissions" / digest(plan_path)
    if plan_path.name == "PLAN.json":
        return folder
    return folder / "admissions" / digest(plan_path)
