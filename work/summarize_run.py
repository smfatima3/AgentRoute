import json
from pathlib import Path
import zipfile

base = Path(__file__).resolve().parents[1] / "outputs" / "qwen3_1_7b_smoke"
records = []
for session_path in sorted((base / "runs").glob("*/session.json")):
    state = json.loads(session_path.read_text())
    entry = {"operation_id": state["plan"]["operation_id"], "status": state["status"],
             "plan": state["plan"], "cleanup_errors": state.get("cleanup_errors", []),
             "results_archive": None, "attempts": []}
    for name in ["serving_preflight.json"]:
        p = session_path.parent / name
        if p.exists():
            entry[name.removesuffix(".json")] = json.loads(p.read_text())
    archive = session_path.parent / "AgentRoute_results.zip"
    if archive.exists():
        entry["results_archive"] = str(archive)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith("/generation_check.json"):
                    entry["generation_check"] = json.loads(z.read(name))
                if "/setup/smoke_results/" in name and name.endswith(".json"):
                    row = json.loads(z.read(name))
                    if "id" in row and "quality" in row:
                        fields = ["id", "dataset", "model", "method", "seed", "split", "status", "quality", "prediction", "format_ok", "final_text", "wall_s", "inference_wall_s", "llm_calls", "total_online_tokens", "usage_complete", "peer_messages", "peer_payload_tokens", "candidate_messages", "hard_budget_violations", "error_type"]
                        entry["attempts"].append({k: row.get(k) for k in fields})
    retrieved = session_path.parent / "retrieved"
    if retrieved.exists():
        generation = retrieved / "project/setup/generation_check.json"
        if generation.exists():
            entry["generation_check"] = json.loads(generation.read_text())
        smoke = retrieved / "project/setup/smoke_results" / state["plan"]["operation_id"]
        existing = {row["id"] for row in entry["attempts"]}
        for path in sorted(smoke.rglob("*.json")):
            row = json.loads(path.read_text())
            if "id" in row and "quality" in row and row["id"] not in existing:
                fields = ["id", "dataset", "model", "method", "seed", "split", "status", "quality", "prediction", "format_ok", "final_text", "wall_s", "inference_wall_s", "llm_calls", "total_online_tokens", "usage_complete", "peer_messages", "peer_payload_tokens", "candidate_messages", "hard_budget_violations", "error_type"]
                entry["attempts"].append({k: row.get(k) for k in fields})
        recovery = session_path.parent / "volume_recovery.json"
        if recovery.exists():
            entry["volume_recovery"] = json.loads(recovery.read_text())
    rows = entry["attempts"]
    if rows:
        entry["totals"] = {"attempts": len(rows), "correct": sum(r["quality"] for r in rows),
                           "format_failures": sum(not r["format_ok"] for r in rows),
                           "llm_calls": sum(r["llm_calls"] for r in rows),
                           "online_tokens": sum(r["total_online_tokens"] for r in rows),
                           "query_wall_s": sum(r["wall_s"] for r in rows),
                           "usage_complete": all(r["usage_complete"] for r in rows),
                           "hard_budget_violations": sum(r["hard_budget_violations"] for r in rows)}
    records.append(entry)
summary = {"purpose": "Initial GPU smoke check; two development questions do not estimate benchmark performance", "operations": records}
(base / "measured_results.json").write_text(json.dumps(summary, indent=2) + "\n")
for entry in records:
    print(json.dumps({"operation_id": entry["operation_id"], "status": entry["status"], "attempts": entry["attempts"], "cleanup_errors": entry["cleanup_errors"]}, indent=2))
