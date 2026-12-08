"""A CPU observer for the campaign. Jobs and links outlive this process."""
import hashlib
import os
from pathlib import Path
import json
import modal

NAME = os.environ.get("AGENTROUTE_MODAL_APP","agentroute-l40s-dec02")
app = modal.App(NAME + "-recovery")
history = modal.Volume.from_name(NAME + "-recovery-log", create_if_missing=True, version=2)
secret = modal.Secret.from_name(NAME + "-pair-root", required_keys=["AR_PAIR_ROOT"])
image = modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    from measurement_limit import deployment_scope
    here = Path(__file__).resolve().parent
    folder = here.parents[1] / "outputs/agentroute_l40s"
    plan_path, images = deployment_scope(folder)
    image = image.add_local_file(plan_path, "/campaign/PLAN.json", copy=True)
    image = image.add_local_file(here/"service.py", "/opt/study/service.py", copy=True)
    image = image.add_local_file(here/"recover_worker.py", "/opt/study/recover_worker.py", copy=True)
    image = image.env({"PYTHONPATH":"/opt/study", "AR_IMAGES":json.dumps(images),"AGENTROUTE_MODAL_APP":NAME,
                       "AR_DEPLOY_SDK":modal.__version__})

@app.function(image=image,volumes={"/audit":history},secrets=[secret],cpu=.25,memory=512,
              max_containers=1, timeout=86400, retries=0)
def follow(until_unix,plan_sha256,calls):
    scope=Path("/campaign/PLAN.json").read_bytes()
    if hashlib.sha256(scope).hexdigest()!=plan_sha256 or set(calls)!=set(json.loads(scope)["jobs"]):
        raise ValueError("Recovery scope differs from the submitted campaign.")
    from recover_worker import follow_campaign
    return follow_campaign(history,until_unix,calls)

