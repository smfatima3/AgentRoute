"""Independent absolute GPU cutoff; does not allocate or restart resources."""
import json,time
from datetime import datetime,timezone
from pathlib import Path
import modal
OUT=Path(__file__).resolve().parent.parent/'outputs/agentroute_compact_v11'
timer=json.loads((OUT/'GPU_TIMER.json').read_text());id=timer['gpu_sandbox'];deadline=timer['cutoff_unix_s']
print(json.dumps({'guard_gpu':id,'absolute_cutoff_unix_s':deadline}),flush=True)
while time.time()<deadline:
    sb=modal.Sandbox.from_id(id)
    if sb.poll() is not None:break
    time.sleep(min(20,max(0,deadline-time.time())))
else:
    sb=modal.Sandbox.from_id(id)
    if sb.poll() is None:sb.terminate(wait=True)
exit_code=modal.Sandbox.from_id(id).poll()
if exit_code is None:raise RuntimeError('GPU stop not confirmed')
result={'gpu_sandbox':id,'absolute_cutoff_unix_s':deadline,'confirmed_stopped_utc':datetime.now(timezone.utc).isoformat(),'exit_code':exit_code,'no_restart':True}
(OUT/'GPU_CUTOFF_CONFIRMATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
