"""Run both GPU studies inside the original release image stored on notebook EBS."""
import fcntl
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from aws_gpu import prepare,root,study,adapted,logs,write_json

def execute(script,args,output,tag,settings):
    output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,DOCKER_HOST="unix://"+str(root/".containers/socket"),**settings)
    cmd=["docker","run","--rm","--gpus","all","--network","host","--cpus","4","--memory","16g","--shm-size","4g",
         "--user",f"{os.getuid()}:{os.getgid()}","-e","USER=agentroute","-e","LOGNAME=agentroute","-e","HOME=/tmp","-e","XDG_CACHE_HOME=/tmp/cache","-e","HF_HUB_OFFLINE=1",
         "-e","PYTHONPATH=/study","-e","VLLM_USE_V1=1","-e","PYTHONUNBUFFERED=1","-e","VLLM_HOST_IP=127.0.0.1",
         "-v",str(study)+":/study:ro","-v",str(root/"weights")+":/weights:ro","-v",str(output)+":/evidence"]
    for name in settings: cmd+=["-e",name]
    if script=="fault_panel.py":
        cmd+=["-v",str(adapted/"fault_panel.py")+":/study/fault_panel.py:ro"]
    codefile=logs/(tag+".log")
    with codefile.open("ab") as f:
        code=subprocess.run(cmd+["--entrypoint","python3","vllm/vllm-openai:v0.8.5","/study/"+script,*args],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    with (output/"exit-codes.jsonl").open("a") as f: print(json.dumps({"tag":tag,"code":code,"time":time.time()}),file=f)
    return code

def main():
    name=sys.argv[1]
    if name not in ("e4","e5"): raise ValueError(name)
    with (root/"runs"/(name+"-frozen.lock")).open("a") as unique:
        fcntl.flock(unique,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(240):
            if (root/"checkpoints/frozen-image-ready").is_file(): break
            time.sleep(5)
        if not (root/"checkpoints/frozen-image-ready").is_file(): raise RuntimeError("Image failed readiness")
        with (root/"runs/gpu.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if name=="e5":
                output=root/"runs/e5-frozen"
                if (output/"verification.json").exists(): return
                if not (output/"interrupt.json").exists():
                    assert execute("reproduce_private.py",["interrupt"],output,"frozen-e5-interrupt",{})==75
                assert (output/"interrupt.json").is_file()
                assert execute("reproduce_private.py",["resume"],output,"frozen-e5-resume",{})==0
                assert (output/"verification.json").is_file()
                return
            from study_peer_client import Peer
            peer=Peer()
            prepare()
            prior=json.loads((study/"e4-prior-index.json").read_text())
            for mode in ("ordinary","constrained"):
                shape=peer.command("shape",mode="fault" if mode=="constrained" else "ordinary")
                for rep in range(3):
                    output=root/"runs"/f"e4-frozen-{mode}-{rep}"
                    output.mkdir(exist_ok=True)
                    if (output/"complete.json").is_file(): continue
                    cases=list(itertools.product([4],["dense","cascade"],["normal","burst","slow","unavailable_once","middleware"]))
                    random.Random(812+rep).shuffle(cases)
                    indices=[]
                    for r in prior:
                        if f"-{mode}-" in r["source"] and r["rep"]==rep:
                            idx=cases.index((r["n"],r["method"],r["scenario"]))
                            assert idx==int(r["source"][-7:-5]) and r["offered"]==32
                            indices.append(idx)
                    settings=dict(LINK_MODE=mode,RELAY_URL=peer.urls["8001"],RELAY_SECRET=peer.data,PRIOR_INDICES=json.dumps(indices),STUDY_OUTPUT="/evidence",STUDY_MODEL="/weights/model")
                    write_json(output/"cohort.json",{"cohort":"AWS test1 to Modal US-West","peer":peer.ident,"prior_indices":indices,"qdisc":shape})
                    assert execute("fault_panel.py",["0",str(rep)],output,f"frozen-e4-{mode}-{rep}",settings)==0
                    assert (output/"complete.json").is_file() and len(list(output.glob("cell-*.json")))+len(indices)==len(cases)

if __name__=="__main__": main()
