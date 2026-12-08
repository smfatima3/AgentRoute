"""Rebuild the closed AgentRoute paper statistics using only local study evidence."""
import csv
import hashlib
import io
import json
import os
import random
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

APP = "agentroute-4200-khan-dec08"
os.environ.update(AGENTROUTE_MODAL_APP=APP, AGENTROUTE_MODAL_WORKSPACE="khansaraworking",
                  AGENTROUTE_RESUME_MANIFEST=f"workspaces/{APP}/worker-layout.json")

from base_images import BUNDLE, LOCAL, RESOURCE_DIR
from campaign_statistics import analyze
from export_evidence import assignments, evidence_cohorts, safe_path
from measurement_limit import execution_plan, read
from quality_audit import records
from quality_statistics import analyze as private_statistics
from report import independent_score

OUT = LOCAL.parent / "agentroute_paper_analysis"


def verify_file(item):
    path, size, expected = item
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    if path.stat().st_size != size or digest.hexdigest() != expected:
        raise ValueError(f"Evidence integrity failure: {path.name}")
    return size


def verify_sources(cohorts):
    files = {}
    counts = Counter()
    for cohort in cohorts:
        for shard, (_, model, primary, references) in assignments(cohort).items():
            base = LOCAL / "evidence" / cohort / shard
            for kind, stages in (("primary", primary), ("reference_only", references)):
                for stage, keys in stages.items():
                    for key in keys:
                        receipt = read(safe_path(base, f"runs/{model}/{stage}/accepted/{key}.json"))
                        if (stage, model, key) != (receipt["stage"], receipt["model"], receipt["key"]):
                            raise ValueError("Receipt identity mismatch")
                        counts[kind] += 1
                        for source in receipt["files"]:
                            path = safe_path(base, source["path"])
                            expected = (source["bytes"], source["sha256"])
                            if files.setdefault(path, expected) != expected:
                                raise ValueError("Conflicting evidence digests")
    with ThreadPoolExecutor(max_workers=4) as pool:
        total = sum(pool.map(verify_file, ((p, *v) for p, v in files.items())))
    return dict(receipts=dict(counts), unique_files=len(files), bytes_verified=total)


def rerun_private(model, audit):
    reference_only = set(read(LOCAL/"PLAN.json")["jobs"].get("quality-"+model.lower(), {})
                         .get("reference_only", {}).get("e3", []))
    repeats = {}
    with TemporaryDirectory(dir=OUT) as folder:
        shard = Path(folder)/"shard0"
        shard.mkdir()
        for cohort in ("a100", "l40s"):
            originals = {}
            for key, (receipt, path) in records(cohort, model, "e3"):
                row = read(path)
                if not independent_score(row):
                    raise ValueError("Independent private-clue score disagreement")
                originals[key] = (receipt["files"][0]["sha256"],row["vote"]["selected_answer"])
                if cohort == "l40s" and key in reference_only:
                    continue
                target = shard/(key+".json")
                if target.exists():
                    raise ValueError("Duplicate private-clue result")
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copyfile(path, target)
            for key, (receipt, path) in records(cohort, model, "e5"):
                row = read(path)
                digest, answer = originals[key]
                match = answer == row["vote"]["selected_answer"]
                if (key in repeats or digest != receipt["reference_sha256"] or
                        match != receipt["match"] or not independent_score(row)):
                    raise ValueError("Repeat verification disagreement")
                repeats[key] = match
        stats = private_statistics(Path(folder))
    if stats != audit["e3_statistics"] or repeats != {r["key"]: r["match"] for r in audit["repeats"]}:
        raise ValueError("Recomputed private-clue or repeat estimates differ from frozen audit")
    return stats


def token_intervals(heldout):
    selected = set(heldout["selected_questions"])
    rows = {(r["model"], r["dataset"], r["method"], r["question"]):r
            for r in heldout["all_heldout_rows"]
            if r["group"] in ("main_mmlu","short_bbh") and r["question"] in selected}
    for pair in heldout["paired"]:
        model, dataset, other = pair["model"], pair["dataset"], pair["other"]
        pairs = []
        for q in sorted(selected):
            a, b = (rows.get((model,dataset,m,q)) for m in ("cascade",other))
            if a and b and a["usage_complete"] and b["usage_complete"] and None not in (a["tokens"],b["tokens"]):
                pairs.append((a["tokens"],b["tokens"]))
        if len(pairs) != pair["tokens"]["n"]:
            raise ValueError("Token-pair denominator mismatch")
        if pairs:
            def saving(sample):
                return 1 - sum(a for a,_ in sample)/sum(b for _,b in sample)
            if abs(saving(pairs)-pair["relative_token_reduction"]) > 1e-12:
                raise ValueError("Token-ratio mismatch")
            rng = random.Random(817)
            draws = sorted(saving(rng.choices(pairs,k=len(pairs))) for _ in range(5000))
            pair["token_reduction_question_bootstrap_95"] = [draws[124],draws[4874]]


def historical():
    archive = BUNDLE/"prior_evidence.zip"
    checksum = read(BUNDLE/"PACKAGE_SHA256.json")["prior_evidence.zip"]
    verify_file((archive,archive.stat().st_size,checksum))
    with zipfile.ZipFile(archive) as z:
        prefix = "heldout/statistics/"
        data = json.loads(z.read(prefix+"QUALITY_STATISTICS.json"))
        with z.open(prefix+"QUESTION_RESULTS.csv") as src:
            rows = list(csv.DictReader(io.TextIOWrapper(src,encoding="utf-8",newline="")))
    if len(rows) != data["held_out_records"]:
        raise ValueError("Historical census mismatch")
    for dataset, panel in data["primary"].items():
        for method, arm in panel["summaries"].items():
            group = {"mmlu":"main_mmlu","bbh":"short_bbh"}[dataset]
            rs = [r for r in rows if (r["dataset"],r["method"],r["group"])==(dataset,method,group)]
            if (len(rs),sum(float(r["quality"]) for r in rs),sum(int(r["total_online_tokens"]) for r in rs)) != (
                    arm["n"],arm["correct"],arm["total_tokens"]):
                raise ValueError(f"Historical primary tally disagrees: {dataset} {method}")
    return dict(study=data, archive_sha256=checksum)


def main():
    OUT.mkdir(exist_ok=True)
    scope = execution_plan(LOCAL)
    cohorts = evidence_cohorts(scope)
    closed = read(RESOURCE_DIR/"TRANSPORT_CLOSED.json")
    print("Verifying primary and reference evidence from five local cohorts",flush=True)
    integrity = verify_sources(cohorts)
    print(integrity,flush=True)
    stats = analyze(scope, cohorts)
    totals = {k:sum(v.values()) for k,v in stats["coverage"].items()}
    if (stats["saved_primary"] != closed["accepted"] or totals["transport"] != closed["verified_transport"] or
            stats["saved_primary"] != integrity["receipts"]["primary"] or
            closed["current_study_target"]-stats["saved_primary"] != closed["remaining_heldout"]):
        raise ValueError("Coverage differs from the signed-off closure")
    print("Reparsed receiver captures and systems events",totals,flush=True)
    for model, audit in stats["private_clue_and_repeats"].items():
        rerun_private(model,audit)
    token_intervals(stats["heldout"])
    stats["integrity"] = integrity
    stats["closure"] = closed
    stats["historical_heldout"] = historical()
    target = OUT/"statistics.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(target)
    print("Statistics written",target,flush=True)


if __name__ == "__main__":
    main()
