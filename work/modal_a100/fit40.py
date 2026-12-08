"""A bounded 14B serving check using the frozen engine and a 16-agent fan-out."""
import concurrent.futures
import os
import subprocess
from common import OUT,save
from models import server
from live_panel import infer
OUT.mkdir(exist_ok=True,parents=True)
gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True).strip()
if "A100" not in gpu or not 38500<=int(gpu.split(",")[1].split()[0])<=42500:raise RuntimeError(gpu)
os.environ["AR_MODEL"]="Qwen/Qwen3-14B"
save(OUT/"probe.json",dict(stage="starting",gpu=gpu))
try:
    with server("14B",OUT):
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            rows=list(pool.map(infer,[(i,"Write the letter A. End with FINAL: A.",17+i) for i in range(16)]))
        assert len(rows)==16 and all(r["tokens"]["completion_tokens"]>0 for r in rows)
        save(OUT/"probe.json",dict(stage="passed",gpu=gpu,parallel_calls=16,model="Qwen/Qwen3-14B",max_model_len=8192,precision="bfloat16",responses=[r["tokens"] for r in rows],scope="startup and representative fan-out, separate from study results"))
except Exception:
    import traceback
    save(OUT/"probe.json",dict(stage="failed",gpu=gpu,error=traceback.format_exc()))
    raise

