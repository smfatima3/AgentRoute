import collections
import json
import math
from pathlib import Path
import statistics
import zipfile

base=Path(__file__).resolve().parents[1]/"outputs/qwen3_1_7b_50"
sessions=sorted((base/"runs").glob("*/session.json"))
state=json.loads(sessions[-1].read_text(encoding="utf-8"))
folder=sessions[-1].parent
operation=state["plan"]["operation_id"]
raw_root=folder/"retrieved"
archive=folder/"AgentRoute_results.zip"
if archive.exists() and not raw_root.exists():
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if ("/setup/smoke_results/"+operation+"/" in name or name.endswith("/setup/generation_check.json") or name in ["project/configs/study.json","project/data/manifest.json"]):
                target=(raw_root/name).resolve()
                if not target.is_relative_to(raw_root.resolve()):raise RuntimeError("Unsafe export path")
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(name))
paths=sorted((raw_root/"project/setup/smoke_results"/operation).rglob("*.json"))
rows=[];job=None
for path in paths:
    d=json.loads(path.read_text(encoding="utf-8"))
    if "id" in d and "quality" in d:rows.append(d)
    elif path.name=="job.json":job=d
assert job is not None
assert len(rows)==50, "Expected 50 saved attempts, found "+str(len(rows))
assert len({r["id"] for r in rows})==50
assert set(job["ids"])=={r["id"] for r in rows}
assert all(r["model"]=="Qwen/Qwen3-1.7B" and r["method"]=="cascade" and r["seed"]==17 and r["split"]=="dev" for r in rows)
lookup={r["id"]:r for r in rows}
rows=[lookup[x] for x in job["ids"]]
category=collections.defaultdict(lambda:{"calls":0,"prompt_tokens":0,"completion_tokens":0,"call_wall_s":0.0})
for r in rows:
    assert len(r["calls"])==r["llm_calls"]
    if r["usage_complete"]:
        assert sum(c["prompt_tokens"]+c["completion_tokens"] for c in r["calls"])==r["total_online_tokens"]
    for c in r["calls"]:
        group=category[c["category"]]
        group["calls"]+=1
        group["prompt_tokens"]+=c.get("prompt_tokens") or 0
        group["completion_tokens"]+=c.get("completion_tokens") or 0
        group["call_wall_s"]+=c.get("wall_s") or 0
latencies=sorted(r["wall_s"] for r in rows)
def percentile(p):
    location=(len(latencies)-1)*p
    low=math.floor(location);high=math.ceil(location)
    return latencies[low]+(latencies[high]-latencies[low])*(location-low)
correct=sum(r["quality"] for r in rows)
format_fail=sum(r["status"]=="ok" and r.get("format_ok") is False for r in rows)
incorrect_valid=sum(r["status"]=="ok" and r.get("format_ok") is True and r["quality"]==0 for r in rows)
errors=sum(r["status"]!="ok" for r in rows)
assert correct+format_fail+incorrect_valid+errors==50
prompt=sum(c["prompt_tokens"] for c in category.values())
completion=sum(c["completion_tokens"] for c in category.values())
fields=["id","status","quality","prediction","format_ok","final_text","wall_s","inference_wall_s","llm_calls","total_online_tokens","usage_complete","peer_messages","peer_payload_tokens","candidate_messages","hard_budget_violations","routing_wall_s","embedding_wall_s","error_type"]
summary={"operation_id":operation,"model":"Qwen/Qwen3-1.7B","method":"cascade","dataset":"mmlu","split":"dev","seed":17,
         "planned_questions":50,"saved_attempts":50,"unique_question_ids":50,"correct":correct,"accuracy":correct/50,
         "incorrect_with_valid_format":incorrect_valid,"format_failures":format_fail,"inference_errors":errors,
         "literal_answer_placeholder_in_final_text":sum("<answer>" in r.get("final_text","").lower() for r in rows),
         "usage_complete_questions":sum(r["usage_complete"] for r in rows),
         "llm_calls":sum(r["llm_calls"] for r in rows),"prompt_tokens":prompt,"completion_tokens":completion,"total_online_tokens":prompt+completion,
         "tokens_per_question":(prompt+completion)/50,
         "query_wall_s":{"total":sum(latencies),"mean":statistics.mean(latencies),"median":statistics.median(latencies),"p90":percentile(.90),"p95":percentile(.95),"min":min(latencies),"max":max(latencies)},
         "calls_by_category":dict(category),"peer_deliveries":sum(r["peer_messages"] for r in rows),
         "candidate_peer_messages":sum(r["candidate_messages"] or 0 for r in rows),"delivered_peer_payload_tokens":sum(r["peer_payload_tokens"] for r in rows),
         "hard_budget_violations":sum(r["hard_budget_violations"] for r in rows),
         "routing_wall_s":sum(r["routing_wall_s"] or 0 for r in rows),"embedding_wall_s":sum(r["embedding_wall_s"] or 0 for r in rows),
         "plan":state["plan"],"job_provenance":job,"attempt_summaries":[{k:r.get(k) for k in fields} for r in rows],
         "interpretation":"Single-seed 50-question development pilot, unchanged prompts and scorer. All failed scores retained. Not a full benchmark or baseline comparison. Two IDs overlap the earlier two-question smoke run."}
old_path=base.parent/"qwen3_1_7b_smoke/measured_results.json"
if old_path.exists():
    old=json.loads(old_path.read_text(encoding="utf-8"))["operations"][0]
    overlap=[{"id":r["id"],"earlier_quality":r["quality"],"current_quality":lookup[r["id"]]["quality"],"earlier_final_text":r["final_text"],"current_final_text":lookup[r["id"]]["final_text"]} for r in old["attempts"] if r["id"] in lookup]
    summary["overlap_with_initial_smoke"]=overlap
(base/"stats.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k not in ["plan","job_provenance","attempt_summaries","overlap_with_initial_smoke"]},indent=2))
