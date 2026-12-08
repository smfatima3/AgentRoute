"""Continue the bounded results task after confirming its predecessor finished."""
import datetime
import json
from pathlib import Path
import time
import modal
from modal.exception import ExecutionError
reg=Path(__file__).resolve().parents[2]/"outputs/agentroute_modal_a100"
target=reg/"collector-call.json"
volume="agentroute-paper-a100-dec01-final"
if target.exists():
    d=json.loads(target.read_text())
    call=modal.FunctionCall.from_id(d["id"])
    try:
        call.get(timeout=0)
    except (TimeoutError,modal.exception.TimeoutError):
        print("Result collector is already running",d["id"]);raise SystemExit(0)
    except Exception as e:
        # Only a persisted exception from the remote job justifies replacement.
        if isinstance(e,(modal.exception.ConnectionError,modal.exception.NotFoundError)):raise
        failure=modal.Volume.from_name(volume)
        if not any("collector-failure-" in x.path and x.mtime>=d["submitted"]-2 for x in failure.iterdir("checkpoints")):raise
        print("Previous collector failed",type(e).__name__,flush=True)
    else:
        try:
            final=json.loads(b"".join(modal.Volume.from_name(volume).read_file("exports/FINAL.json")))
        except FileNotFoundError:final={}
        if final.get("verified"):print("Verified archive exists");raise SystemExit(0)
    target.replace(reg/("collector-attempt-"+d["id"]+".json"))
c=modal.Function.from_name("agentroute-a100-results-dec01","collect").spawn()
target.write_text(json.dumps(dict(id=c.object_id,volume=volume,submitted=time.time()),indent=2))
print("Result collector",c.object_id,flush=True)

