import json
from pathlib import Path
import modal
root=Path(__file__).resolve().parents[1]
records=sorted((root/"outputs/qwen3_1_7b_smoke/runs").glob("*/session.json"))
state=json.loads(records[-1].read_text())
sb=modal.Sandbox.from_id(state["gpu_sandbox"])
print("GPU sandbox status code:",sb.poll(),flush=True)
if sb.poll() is None:
    for cmd in [("nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv"),
                ("tail", "-n", "60", "/gpu-logs/"+state["plan"]["operation_id"]+"/server.log")]:
        process=sb.exec(*cmd,timeout=30,stderr=modal.stream_type.StreamType.STDOUT)
        print(process.stdout.read(),flush=True)
        print("Inspection command exit:",process.wait(),flush=True)
