"""Freeze the reduced continuation using task definitions and accepted IDs only."""
from collections import Counter, defaultdict
import hashlib

from base_images import BUNDLE, LOCAL
from measurement_limit import check_scope, digest, identities, read
from submit import write


def heldout_blocks(tasks, saved):
    questions = defaultdict(dict)
    for task in tasks:
        if task["group"] in ("main_mmlu", "short_bbh"):
            questions[task["dataset"], task["question_id"]][task["method"]] = task["task_id"]

    methods = {"cascade", "dense", "no_comm", "safesieve", "card", "selforg", "agentnet", "single"}
    buckets = defaultdict(list)
    for (dataset, question), arms in questions.items():
        if set(arms) != methods:
            raise ValueError(f"Incomplete frozen comparison for {question}")
        block = {("heldout", model, key) for model in ("8B", "14B") for key in arms.values()}
        rank = hashlib.sha256(("AgentRoute-4200-v1/" + question).encode()).hexdigest()
        buckets[dataset].append((rank, question, block - saved))
    for bucket in buckets.values():
        bucket.sort()
    # Keep the original two MMLU questions per BBH question in the candidate order.
    if len(buckets["mmlu"]) != 2 * len(buckets["bbh"]):
        raise ValueError("The frozen benchmark mixture changed")
    ordered = []
    for i, bbh in enumerate(buckets["bbh"]):
        ordered.extend(buckets["mmlu"][2*i:2*i+2])
        ordered.append(bbh)
    return [(q, keys) for _, q, keys in ordered if keys]


def select_whole_questions(blocks, allowance):
    # A suffix table lets us fill the final slots without dropping a comparison arm.
    reachable = [set() for _ in range(len(blocks) + 1)]
    reachable[-1].add(0)
    for i in reversed(range(len(blocks))):
        cost = len(blocks[i][1])
        tail = reachable[i+1]
        reachable[i] = tail | {n + cost for n in tail if n + cost <= allowance}
    if allowance not in reachable[0]:
        raise ValueError("The allowance cannot be filled by complete question comparisons")
    selected = []
    for i, (question, keys) in enumerate(blocks):
        if allowance - len(keys) in reachable[i+1]:
            selected.append((question, keys))
            allowance -= len(keys)
    return selected


def build():
    limit = read(LOCAL / "MEASUREMENT_LIMIT.json")
    original = read(LOCAL / "PLAN.json")
    prior = read(LOCAL / limit["prior_keys"])
    cutoff = read(LOCAL / limit["cutoff_keys"])
    saved = identities(prior["shards"], "stages") | identities(cutoff["shards"], "accepted")
    available = identities(original["jobs"], "targets") - saved
    remaining = limit["maximum_total"] - len(saved)
    systems = {unit for unit in available if unit[0] in ("transport", "e4", "live")}
    tasks_path = BUNDLE / "inputs/heldout-plan.json"
    if digest(tasks_path) != read(BUNDLE / "PACKAGE_SHA256.json")["inputs/heldout-plan.json"]:
        raise ValueError("The held-out task definitions differ from the frozen package")
    tasks = read(tasks_path)
    blocks = select_whole_questions(heldout_blocks(tasks, saved), remaining - len(systems))
    selected = set(systems)
    for _, keys in blocks:
        selected.update(keys)
    if len(selected) != remaining or not selected <= available:
        raise ValueError("The continuation does not match the frozen task scope")
    method = {task["task_id"]: task["method"] for task in tasks}
    jobs = {}
    for label, spec in original["jobs"].items():
        targets = {stage: [key for key in keys if (stage, spec["model"], key) in selected]
                   for stage, keys in spec["targets"].items()}
        if not any(targets.values()):
            continue
        methods = {method[key] for key in targets.get("heldout", [])}
        jobs[label] = dict(spec, targets=targets, reference_only={},
                           methods=[m for m in spec["methods"] if m in methods],
                           accepted_at_cutoff=cutoff["shards"][label]["accepted"])
    additions = Counter(stage for stage, _, _ in selected)
    panels = {s: dict(saved=r["accepted"], additional=additions[s],
                      target=r["accepted"] + additions[s], original_target=r["planned"])
              for s, r in cutoff["panels"].items()}
    plan = dict(effective_date=limit["effective_date"], expected=limit["maximum_total"], previous=len(saved),
                remaining=remaining, original_expected=original["expected"], panels=panels,
                selection="Finish physical transport, E4 and live scaling. Use the remaining slots for whole held-out question comparisons, with all eight methods on both models. Rank question IDs by a fixed hash and use the first feasible complete blocks in a two-MMLU, one-BBH candidate order.",
                heldout_questions=[q for q, _ in blocks], jobs=jobs,
                basis_sha256={p: digest(LOCAL / p) for p in ("PLAN.json",limit["prior_keys"],limit["cutoff_keys"])},
                heldout_manifest_sha256=digest(tasks_path))
    if identities(jobs, "targets") != selected:
        raise ValueError("The worker assignments differ from the selected measurements")
    check_scope(LOCAL, plan)
    return plan


if __name__ == "__main__":
    plan = build()
    write(LOCAL / "RESUME_PLAN.json", plan)
    print(plan["previous"], "saved +", plan["remaining"], "scheduled in the plan =", plan["expected"])
    print({s: r["additional"] for s, r in plan["panels"].items()})
    print("Held-out question blocks", dict(Counter(q.split("/")[0] for q in plan["heldout_questions"])))
