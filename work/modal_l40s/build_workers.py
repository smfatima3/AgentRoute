"""Publish the frozen study and the L40S adaptation, excluding all account credentials."""
import concurrent.futures
import json
from pathlib import Path
import sys
import modal
from base_images import APP,BUNDLE,LOCAL,RESOURCE_DIR,WORKSPACE
from measurement_limit import digest, execution_plan
def main():
    plan_path=execution_plan(LOCAL)
    plan_sha=digest(plan_path)
    app=modal.App.lookup(APP)
    def build(kind):
        base=json.loads((RESOURCE_DIR/(kind+"-base.json")).read_text())["image"]
        img=modal.Image.from_id(base)
        for d in ("study","runner","inputs"):
            img=img.add_local_dir(BUNDLE/d,"/paper/"+d,copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
        img=img.add_local_dir(LOCAL/"runtime","/paper/runner",copy=True,ignore=["**/__pycache__/**","**/*.pyc","run_worker.py"])
        img=img.add_local_file(Path(__file__).with_name("run_worker.py"),"/paper/runner/run_worker.py",copy=True)
        img=img.add_local_file(plan_path,"/paper/inputs/L40S_PLAN.json",copy=True)
        if kind=="held":img=img.add_local_dir(LOCAL/"seeds","/paper/seeds",copy=True)
        img=img.build(app)
        (RESOURCE_DIR/(kind+"-worker.json")).write_text(json.dumps({"image":img.object_id,"base":base,"plan_sha256":plan_sha,"workspace":WORKSPACE}))
        print("Worker image",kind,img.object_id,flush=True)
    kinds=sys.argv[1:] or ["cpu","gpu","held"]
    if not set(kinds).issubset({"cpu","gpu","held"}):
        raise ValueError("Invalid worker kind.")
    with modal.enable_output(),concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(build,kinds))
if __name__=="__main__":main()

