"""Redistribute pending transport cases without separating matched comparisons."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def build_layout(folder, source, workers):
    original = json.loads(source.read_bytes())
    bundle = json.loads((folder.parent / "agentroute_a100/AgentRoute_A100/inputs/transport_input.json").read_bytes())
    tasks = {task["task_id"]: task for task in bundle["tasks"]}
    groups = {}
    for label, job in original["jobs"].items():
        if job["kind"] != "transport":
            continue
        if any(job["reference_only"].values()):
            raise ValueError("Transport reference assignments require an explicit layout")
        grouped = defaultdict(list)
        for key in job["targets"]["transport"]:
            task = tasks[key]
            if task["repetition"] != job["rep"]:
                raise ValueError("Transport repetition differs from its source job")
            group = (task["group"], task["agents"], task["mode"], task["load"])
            grouped[group].append(key)
        groups[label] = []
        for (_, agents, mode, load), keys in grouped.items():
            rate = bundle["rates"][f"{agents}/{mode}"][load]
            duration = len(keys) * (10 + max(60, math.ceil(1000 / rate)))
            groups[label].append((duration, keys))
    if not len(groups) <= workers <= sum(len(items) for items in groups.values()):
        raise ValueError("Worker count would leave a repetition or a worker empty")
    slots = dict.fromkeys(groups, 1)
    workload = {label: sum(d for d, _ in items) for label, items in groups.items()}
    while sum(slots.values()) < workers:
        choices = [label for label in groups if slots[label] < len(groups[label])]
        label = max(choices, key=lambda name: workload[name] / slots[name])
        slots[label] += 1
    jobs = {}
    for label, job in original["jobs"].items():
        if label not in groups:
            jobs[label] = job
            continue
        bins = [[] for _ in range(slots[label])]
        costs = [0] * len(bins)
        for duration, keys in sorted(groups[label], key=lambda item: -item[0]):
            index = min(range(len(bins)), key=costs.__getitem__)
            bins[index].extend(keys)
            costs[index] += duration
        for index, keys in enumerate(bins, 1):
            jobs[f"{label}-w{index:02d}"] = {
                **job, "targets": {"transport": keys},
                "accepted_at_cutoff": {"transport": []},
            }
    def units(roster):
        return sorted((stage, job["model"], job["rep"], key)
                      for job in roster.values() for stage, keys in job["targets"].items() for key in keys)
    before, after = units(original["jobs"]), units(jobs)
    if before != after or len(set(after)) != len(after) or len(after) != original["remaining"]:
        raise ValueError("Worker layout changed the set of outstanding measurements")
    return {**original, "jobs": jobs, "transport_workers": workers,
            "source_manifest": source.relative_to(folder).as_posix(),
            "source_manifest_sha256": sha256(source.read_bytes()).hexdigest()}


def main():
    from measurement_limit import execution_plan, resource_folder
    folder = Path(__file__).resolve().parents[2] / "outputs/agentroute_l40s"
    source = execution_plan(folder)
    data = build_layout(folder, source, int(sys.argv[1]))
    path = resource_folder(folder) / "worker-layout.json"
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError("A different worker layout has already been saved")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{data['remaining']} unique measurements, {len(data['jobs'])} jobs, "
          f"{data['transport_workers']} transport workers")


if __name__ == "__main__":
    main()
