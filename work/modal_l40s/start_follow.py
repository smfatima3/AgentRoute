"""Register the single on-provider recovery observer."""
import json
import time
import modal
from base_images import LOCAL,APP
from submit import write
from measurement_limit import admission_folder, digest, execution_plan

if __name__=="__main__":
    scope=execution_plan(LOCAL,reserve=True)
    run=admission_folder(LOCAL,scope)
    reg=run/"recovery-call.json"
    if reg.exists():
        print("Registered",json.loads(reg.read_bytes())["call"])
    else:
        end=json.loads((run/"admission.json").read_bytes())["submitted_unix"]+24*3600
        calls={p.stem:json.loads(p.read_bytes())["call"] for p in (run/"jobs").glob("*.json")}
        call=modal.Function.from_name(APP+"-recovery","follow").spawn(end,digest(scope),calls)
        write(reg,dict(call=call.object_id,started=time.time(),until=end,volume=APP+"-recovery-log"))
        print("Running",call.object_id,flush=True)

