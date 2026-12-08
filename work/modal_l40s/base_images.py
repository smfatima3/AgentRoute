"""Stage the receiver image and the pinned inference/client environments on the new account."""
import concurrent.futures
import json
import os
from pathlib import Path
import modal
from modal.config import config
from measurement_limit import resource_folder
import time
ROOT=Path(__file__).resolve().parents[2]
BUNDLE=ROOT/"outputs/agentroute_a100/AgentRoute_A100"
LOCAL=ROOT/"outputs/agentroute_l40s"
APP=os.environ.get("AGENTROUTE_MODAL_APP","agentroute-l40s-dec02")
WORKSPACE=os.environ.get("AGENTROUTE_MODAL_WORKSPACE","hinacookingdo")
RESOURCE_DIR=resource_folder(LOCAL)
COHORT=RESOURCE_DIR.name if RESOURCE_DIR != LOCAL else WORKSPACE
FINAL_EXPORT=os.getenv("AR_EXPORT_RESULTS")=="1"
RESULTS_DIR=RESOURCE_DIR/("final" if FINAL_EXPORT else "cutoff")
COVERAGE_FILE="coverage.json" if FINAL_EXPORT else "checkpoint.json"
def record(kind,image):
    RESOURCE_DIR.mkdir(parents=True,exist_ok=True)
    p=RESOURCE_DIR/(kind+"-base.json")
    p.write_text(json.dumps(dict(image=image.object_id,kind=kind,created=time.time(),workspace=WORKSPACE)))
    print(kind,image.object_id,flush=True)
def main():
    app=modal.App.lookup(APP,create_if_missing=True)
    def build(kind):
        if kind=="peer":
            img=modal.Image.debian_slim(python_version="3.12").apt_install("iproute2","tcpdump","socat","openssl","iputils-ping","ca-certificates")
            img=img.add_local_file(BUNDLE/"runner/receiver.py","/paper/runner/receiver.py",copy=True).add_local_file(ROOT/"work/modal_a100/net_peer.py","/paper/runner/net_peer.py",copy=True)
        elif kind=="cpu":img=modal.Image.debian_slim(python_version="3.12").pip_install("requests==2.32.5")
        else:
            img=modal.Image.from_registry("vllm/vllm-openai:v0.8.5").entrypoint([])
            if kind=="held":
                img=img.add_local_file(BUNDLE/"inputs/client.lock","/tmp/ar-client.lock",copy=True).run_commands("python3 -m virtualenv --version >/dev/null 2>&1 || python3 -m pip install virtualenv","python3 -m virtualenv /paper/.envs/client","/paper/.envs/client/bin/python -m pip install -r /tmp/ar-client.lock","/paper/.envs/client/bin/python -m pip check")
        record(kind,img.build(app))
    with modal.enable_output(),concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(build,("peer","cpu","gpu","held")))
if __name__=="__main__":main()

