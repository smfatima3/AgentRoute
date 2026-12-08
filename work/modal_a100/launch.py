"""Launch only the two authorized quality workers in the verified Modal workspace."""
import concurrent.futures
import json
from pathlib import Path
import sys
import time
import modal
from modal.exception import NotFoundError
here=Path(__file__).resolve().parent
root=here.parents[1]
bundle=root/"outputs/agentroute_a100/AgentRoute_A100"
registry=root/"outputs/agentroute_modal_a100"
registry.mkdir(exist_ok=True)
NAME="agentroute-paper-a100-dec01"
app=modal.App.lookup(NAME,create_if_missing=True)
def record(path,info):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(info,indent=2));tmp.replace(path)
def main():
    with modal.enable_output():
        img=modal.Image.from_registry("vllm/vllm-openai:v0.8.5").entrypoint([])
        for d in ("study","runner"):
            img=img.add_local_dir(bundle/d,"/paper/"+d,copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
        img=img.add_local_file(bundle/"inputs/revisions.json","/paper/inputs/revisions.json",copy=True).add_local_file(here/"quality_worker.py","/paper/runner/quality_worker.py",copy=True).build(app)
        def launch(model):
            name=NAME+"-quality-"+model.lower()
            record_path=registry/(name+".json")
            if record_path.exists():
                rec=json.loads(record_path.read_text());sb=modal.Sandbox.from_id(rec["id"])
                print(model,"registered",sb.object_id,"exit",sb.poll(),flush=True);return
            vol=modal.Volume.from_name(name,create_if_missing=True,version=2)
            cache=modal.Volume.from_name(NAME+"-hf-"+model.lower(),create_if_missing=True,version=2)
            try: sb=modal.Sandbox.from_name(NAME,name)
            except NotFoundError:
                sb=modal.Sandbox.create("python3","-u","/paper/runner/quality_worker.py",model,app=app,name=name,image=img,gpu="A100-80GB",cpu=4,memory=32768,timeout=86400,volumes={"/evidence":vol,"/cache":cache},env={"AGENTROUTE_RESULTS":"/evidence","PYTHONPATH":"/paper/study:/paper/runner","HF_HOME":"/cache/hf","VLLM_USE_V1":"1","PYTHONUNBUFFERED":"1","HF_HUB_DISABLE_XET":"1"},tags={"study":NAME,"panel":"e3-e5","model":model})
            record(record_path,dict(id=sb.object_id,workspace="shahmuhammadali590",app=NAME,volume=name,cache=cache.name,model=model,panels=["e3","e5"],image=img.object_id,registered_unix=time.time()))
            print(model,"submitted",sb.object_id,flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(launch,["8B","14B"]))
if __name__=="__main__":main()

