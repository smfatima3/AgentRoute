"""Pack the scripts and small design inputs needed on test1."""
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = root / "work/sagemaker_test1"
out = root / "outputs/agentroute_five_experiments"
package = root / "outputs/sagemaker_test1/launch-inputs.zip"
with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("__init__.py", "answer_keys.py", "evaluation.py", "evidence_policy.py", "prompts.py"):
        z.write(root / "work/agentroute_v12/package/agentroute" / name, "study/agentroute/" + name)
    for name in ("private_quality.py","reproduce_private.py","quality_statistics.py","fault_panel.py","route_service.py"):
        z.write(root / "work/five_experiments" / name, "study/" + name)
    z.write(src / "start_e5.sh", "start_e5.sh")
    z.write(root / "work/five_experiments/summarize_live_panel.py", "work/five_experiments/summarize_live_panel.py")
    z.write(out / "live_results/cells.json", "outputs/agentroute_five_experiments/live_results/cells.json")
    z.write(out / "transport_input.json", "study/transport_input.json")
    z.write(root / "work/agentroute_v12/physical_node.py", "study/physical_node.py")
    z.write(out / "e4_paused/manifest.json", "study/e4-prior-hashes.json")
    z.writestr("study/e4-prior-index.json", json.dumps([
        {"source": p.name, **{k:r[k] for k in ("rep","scenario","method","n","offered")}}
        for p in sorted((out / "e4_paused").glob("*cell-*.json"))
        for r in [json.loads(p.read_text())]
    ]))
print(package, package.stat().st_size)
