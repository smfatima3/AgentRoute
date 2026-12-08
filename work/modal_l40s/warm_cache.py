"""Download the pinned model on a CPU sandbox before allocating L40S time."""
import concurrent.futures
import json
from pathlib import Path
import time
import modal
from base_images import APP,BUNDLE,LOCAL,RESOURCE_DIR
from measurement_limit import execution_plan, read

WARM = """
import json, os, pathlib, subprocess, time, traceback
from huggingface_hub import snapshot_download
base=pathlib.Path('/cache')
def write(name,data):
    dest=base/name;tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(dest);subprocess.run(['sync','/cache'],check=True)
try:
    repo=os.environ['AR_MODEL'];rev=os.environ['AR_REV']
    opts=['*.json','*.safetensors','*.txt','*.model','*.jinja']
    path=pathlib.Path(snapshot_download(repo,revision=rev,allow_patterns=opts,max_workers=5))
    index=path/'model.safetensors.index.json'
    files=[path/f for f in set(json.loads(index.read_text())['weight_map'].values())] if index.exists() else list(path.glob('*.safetensors'))
    assert path.name==rev and (path/'config.json').is_file() and files and all(f.is_file() and f.stat().st_size>0 for f in files)
    write('model-ready.json',dict(model=repo,revision=rev,shards=len(files),bytes=sum(f.stat().st_size for f in files),time=time.time()))
except BaseException:
    write('model-error.json',dict(error=traceback.format_exc()[-2200:]))
    raise
"""
def main():
    jobs = read(execution_plan(LOCAL))["jobs"].values()
    models = sorted({job["model"] for job in jobs if job["kind"] != "transport"})
    if not models:
        return
    app=modal.App.lookup(APP,create_if_missing=True)
    img=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface-hub==0.34.4")
    revisions=json.loads((BUNDLE/"inputs/revisions.json").read_text())
    def warm(model):
        name=APP+"-weights-"+model.lower()
        v=modal.Volume.from_name(name,create_if_missing=True,version=2)
        try:
            info=json.loads(b"".join(v.read_file("model-ready.json")))
            if info["revision"]!=revisions[model]:raise ValueError("Wrong weight revision")
            print(model,"ready",flush=True);return
        except FileNotFoundError:pass
        try:s=modal.Sandbox.from_name(APP,name)
        except modal.exception.NotFoundError:
            s=modal.Sandbox.create("python3","-u","-c",WARM,app=app,name=name,image=img,volumes={"/cache":v},timeout=3600,cpu=2,memory=8192,env={"HF_HOME":"/cache/hf","HF_HUB_DISABLE_XET":"1","AR_MODEL":"Qwen/Qwen3-"+model,"AR_REV":revisions[model]},tags={"campaign":APP,"panel":"weights","model":model})
        (RESOURCE_DIR/(name+".json")).write_text(json.dumps(dict(id=s.object_id,volume=name)))
        print(model,"CPU weight staging",s.object_id,flush=True)
    with concurrent.futures.ThreadPoolExecutor(len(models)) as pool:list(pool.map(warm,models))
if __name__=="__main__":main()

