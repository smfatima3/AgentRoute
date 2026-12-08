"""Wait for durable study receipts, then stop the owned app and analyze all evidence."""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
import subprocess
import sys
import time

import modal

from base_images import APP, COHORT, FINAL_EXPORT, LOCAL, RESOURCE_DIR
from measurement_limit import admission_folder, execution_plan, read
from observe import inspect as inspect_shard
from seal_inventory import provider_state
from submit import write


def verify_jobs(plan, registry):
    expected = sum(len(keys) for job in plan["jobs"].values() for keys in job["targets"].values())
    items = [(label, job, registry) for label, job in plan["jobs"].items()]
    previous = None
    failures = 0
    with ThreadPoolExecutor(12) as pool:
        while True:
            try:
                rows = dict(pool.map(inspect_shard, items))
            except (modal.exception.ConnectionError, TimeoutError, OSError) as exc:
                failures += 1
                if failures >= 5:
                    raise
                print("Transient provider read", type(exc).__name__, flush=True)
                time.sleep(30)
                continue
            failures = 0
            counts = Counter()
            terminal = []
            successes = 0
            for label, row in rows.items():
                for panel, keys in row["accepted"].items():
                    counts[panel] += len(keys)
                statuses = row["supervisor"]
                if any(s in ("FAILURE", "TERMINATED", "TIMEOUT", "INIT_FAILURE") for s in statuses):
                    terminal.append(label)
                successes += bool(statuses) and all(s == "SUCCESS" for s in statuses)
            state = (dict(counts), successes)
            if state != previous:
                print(datetime.now(timezone.utc).isoformat(), "accepted", dict(counts),
                      "workers finished", successes, "/", len(items), flush=True)
            previous = state
            if terminal:
                raise RuntimeError("Inspect terminal workers: "+", ".join(terminal))
            if successes == len(items):
                if sum(counts.values()) != expected:
                    raise ValueError("Successful workers did not produce all assigned receipts")
                return
            time.sleep(45)


def finish():
    if not FINAL_EXPORT or os.getenv("AR_SAVE_CHECKPOINTS") != "0":
        raise ValueError("Use final-export mode with periodic checkpoints disabled")
    scope = execution_plan(LOCAL)
    plan = read(scope)
    registry = admission_folder(LOCAL, scope)
    identifiers = read(RESOURCE_DIR / "app-ids.json")
    launch = read(RESOURCE_DIR / "launch.json")
    app_id = identifiers["experiment"]
    if launch["app"] != APP or launch["app_id"] != app_id or len(identifiers) != 1:
        raise ValueError("Unexpected app identity")
    if {p.stem for p in (registry / "jobs").glob("*.json")} != set(plan["jobs"]):
        raise ValueError("The job registry is incomplete")
    verify_jobs(plan, registry)
    apps, _ = asyncio.run(provider_state(identifiers))
    if apps["experiment"]["state"] not in ("APP_STATE_STOPPED","absent"):
        subprocess.run([sys.executable, "-m", "modal", "app", "stop", "--yes", app_id], check=True)
    for _ in range(30):
        apps, sandboxes = asyncio.run(provider_state(identifiers))
        running = [s for s in sandboxes if not s["ended"] and not s["status"]]
        info = apps["experiment"]
        if not running and not info["active_tasks"] and info["state"] in ("APP_STATE_STOPPED","absent"):
            break
        time.sleep(5)
    else:
        raise RuntimeError("Provider has not confirmed shutdown")
    write(RESOURCE_DIR/"shutdown.json",dict(verified_utc=datetime.now(timezone.utc).isoformat(),
          workspace=launch["workspace"],reason="All admitted measurements returned",apps=apps,
          remaining_tasks=0,remaining_sandboxes=0,remaining_gpus=0))
    import observe
    import export_evidence
    import seal_inventory
    import save_cutoff
    import campaign_statistics
    import pack_checkpoint
    observe.main()
    totals = read(registry / "progress.json")
    if totals["accepted"] != plan["expected"] or totals["remaining"] != 0:
        raise ValueError("Verified study roster is incomplete")
    print("No remaining resources. Exporting and checking every new receipt.", flush=True)
    export_evidence.main(COHORT, 10)
    seal_inventory.main()
    save_cutoff.main()
    campaign_statistics.main()
    pack_checkpoint.pack()


if __name__ == "__main__":
    finish()
