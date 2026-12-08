"""Mirror read-only study volumes and reconcile the stopped campaign with its frozen plan."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import modal
from base_images import APP, COHORT, COVERAGE_FILE, FINAL_EXPORT, LOCAL, RESULTS_DIR, WORKSPACE
from export_evidence import assignments, copy_file, evidence_cohorts, safe_path
from measurement_limit import admission_folder, digest, execution_plan, identities, read
from submit import write


CUTOFF = RESULTS_DIR


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mirror(item):
    volume, name, key, size, captures = item
    root = LOCAL / "evidence" / COHORT / name.removeprefix(APP + "-")
    dest = safe_path(root, key)
    expected = None
    if captures and name.endswith("-peer") and key.endswith(".pcap"):
        try:
            receipt = json.loads(b"".join(volume.read_file(key[:-5]+".json")))
        except (FileNotFoundError,modal.exception.NotFoundError):
            receipt = {}
        if receipt.get("size") == size and receipt.get("sha256") in captures:
            expected = receipt["sha256"]
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(captures[expected], dest)
                except OSError:
                    pass
    copy_file(volume, key, dest)
    if dest.stat().st_size != size:
        raise ValueError("Stored size differs from the final provider inventory")
    digest = file_hash(dest)
    if expected is not None and digest != expected:
        raise ValueError("Receiver capture differs from its provider checksum")
    return dict(volume=name, path=key, bytes=size, sha256=digest)


def transport_journals():
    root = safe_path(LOCAL / "evidence", COHORT)
    result = []
    for sender in sorted(root.glob("transport-*")):
        if sender.name.endswith("-peer"):
            continue
        for path in sorted(sender.glob("runs/shared/transport/attempts/*/*/events.jsonl")):
            states = Counter()
            ids = set()
            malformed = 0
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        malformed += 1
                        continue
                    if event["id"] in ids:
                        raise ValueError("Duplicate event ID in a transport journal")
                    ids.add(event["id"])
                    states[event["state"]] += 1
            key = path.parent.name
            receipt = sender / "runs/shared/transport/accepted" / (key + ".json")
            journal_hash = file_hash(path)
            accepted = receipt.is_file() and any(
                f["path"] == path.relative_to(sender).as_posix() and f["sha256"] == journal_hash
                for f in read(receipt)["files"]
            )
            start = path.parent.parent / (key + "-capture-start.json")
            capture = read(start).get("key") if start.is_file() else None
            captures = list((root / (sender.name+"-peer")).glob("peer/*/"+capture+".pcap")) if capture else []
            result.append(dict(sender=sender.name, task=key, unique_events=len(ids), states=states,
                               malformed_lines=malformed, accepted=accepted, journal_sha256=journal_hash,
                               capture_bytes=sum(p.stat().st_size for p in captures)))
    return result


def main():
    scope = execution_plan(LOCAL)
    plan = read(scope)
    current = read(admission_folder(LOCAL, scope) / "progress.json")
    if any(not r["ended"] and not r["status"] for r in current["resources"]):
        raise RuntimeError("The inventory still includes an active or queued sandbox")
    inv = read(CUTOFF / "volume-inventory.json")
    if inv["scope_sha256"] != digest(scope) or inv["workspace"] != WORKSPACE:
        raise ValueError("Storage inventory belongs to another run")
    captures = {}
    if FINAL_EXPORT:
        for label, (_,model,stages,_) in assignments(COHORT).items():
            root = LOCAL/"evidence"/COHORT/label
            for key in stages.get("transport",[]):
                receipt = read(safe_path(root,f"runs/{model}/transport/accepted/{key}.json"))
                file = next(f for f in receipt["files"] if f["path"].endswith("/receiver.pcap"))
                if file["sha256"] != receipt["capture_sha256"]:
                    raise ValueError("Transport receipt differs from its capture digest")
                captures[file["sha256"]] = safe_path(root,file["path"])
    work = []
    for name, files in inv["volumes"].items():
        volume = modal.Volume.from_name(name)
        work.extend((volume,name,path,size,captures) for path,size,_ in files if not path.startswith("dependencies/"))
    index = []
    errors = []
    with ThreadPoolExecutor(max_workers=9) as pool:
        tasks = {pool.submit(mirror, item): item for item in work}
        for future in as_completed(tasks):
            try:
                index.append(future.result())
            except Exception as exc:
                _,name,key,_,_ = tasks[future]
                errors.append(dict(volume=name,path=key,error=type(exc).__name__))
    ordered = sorted(index, key=lambda r:(r["volume"],r["path"]))
    write(CUTOFF/"mirrored-files.json", dict(files=ordered,errors=errors))
    if errors:
        raise ValueError(f"{len(errors)} incomplete transfers; rerun the read-only export")
    seen = set()
    for cohort in evidence_cohorts(scope):
        summary = read(LOCAL/"evidence"/cohort/"export.json")
        by_panel = Counter()
        if summary["errors"]:
            raise ValueError("Prior export has errors in "+cohort)
        for _,(_,model,stages,_) in assignments(cohort).items():
            for panel, keys in stages.items():
                records = {(panel,model,key) for key in keys}
                if len(records)!=len(keys) or records & seen:
                    raise ValueError("Duplicate receipt in saved cohorts")
                by_panel[panel] += len(keys)
                seen.update(records)
        if +by_panel != Counter(summary["verified"]):
            raise ValueError("Verified export differs from the frozen keys")
    planned = identities(plan["jobs"],"targets")
    acquired = identities(current["shards"],"accepted")
    missing = planned - acquired
    if not acquired <= planned or seen & missing or len(seen)+len(missing)!=plan["expected"]:
        raise ValueError("Scope and verified receipts do not reconcile")
    if FINAL_EXPORT and (missing or len(seen) != read(LOCAL/"MEASUREMENT_LIMIT.json")["maximum_total"]):
        raise ValueError("The final results require every frozen measurement")
    jobs = {}
    for label,spec in plan["jobs"].items():
        targets = {p:[key for key in keys if (p,spec["model"],key) in missing]
                   for p,keys in spec["targets"].items()}
        if any(targets.values()):
            saved = {p:sorted(set(spec.get("accepted_at_cutoff",{}).get(p,[])) |
                              set(current["shards"][label]["accepted"].get(p,[]))) for p in targets}
            jobs[label] = dict(spec, targets=targets, accepted_at_cutoff=saved)
    if identities(jobs,"targets")!=missing:
        raise ValueError("Incomplete resume inventory")
    write(CUTOFF/"remaining-measurements.json",
          dict(parent_scope_sha256=digest(scope),checkpoint_utc=current["utc"],expected=plan["expected"],
               previous=len(seen),remaining=len(missing),jobs=jobs))
    journals = transport_journals()
    write(CUTOFF/"transport-journals.json",journals)
    counts=Counter(p for p,_,_ in seen)
    left=Counter(p for p,_,_ in missing)
    if len(seen)!=current["accepted"] or dict(counts)!={p:r["accepted"] for p,r in current["panels"].items()}:
        raise ValueError("Stored evidence differs from final provider counts")
    write(CUTOFF/COVERAGE_FILE,
          dict(verified_utc=datetime.now(timezone.utc).isoformat(),workspace=WORKSPACE,cohort=COHORT,
               last_receipt_check_utc=current["utc"],target=plan["expected"],saved=len(seen),
               remaining=len(missing),new_on_workspace=len(acquired),per_panel=current["panels"],
               outstanding_by_panel=left,sandboxes_running_or_queued=0,
               mirrored_current_workspace_files=len(index),mirrored_current_workspace_bytes=sum(r["bytes"] for r in index),
               partial_transport_journals=[j for j in journals if not j["accepted"]],
               remaining_manifest_sha256=digest(CUTOFF/"remaining-measurements.json")))
    print("Verified",len(seen),"accepted measurements;",len(missing),"outstanding.",flush=True)
    print("Volume files",len(index),"partial journals",[(j["sender"],j["unique_events"]) for j in journals if not j["accepted"]],flush=True)


if __name__=="__main__":
    main()
