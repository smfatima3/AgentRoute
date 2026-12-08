"""Run the frozen GPU workloads from the notebook's EBS filesystem."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
study = root/"study"
adapted = root/"native-study"
python = root/".gpu/bin/python"
logs = root/"logs"

def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2))
    temp.replace(path)

def prepare():
    adapted.mkdir(exist_ok=True)
    for name in ["agentroute","experiment3.tar.gz","route_service.py","quality_statistics.py"]:
        path = adapted/name
        if not path.exists(): path.symlink_to(study/name)
    replacements = {
        "private_quality.py":[("pathlib.Path('/evidence')","pathlib.Path(os.environ['STUDY_OUTPUT'])")],
        "reproduce_private.py":[("Path('/study/experiment3.tar.gz')","Path(__file__).with_name('experiment3.tar.gz')"),("Path('/tmp/original')","ROOT/'original'"),("model='/weights/model'","model=os.environ['STUDY_MODEL']")],
        "fault_panel.py":[("Path('/evidence')","Path(os.environ['STUDY_OUTPUT'])"),("'/study/route_service.py'","str(Path(__file__).with_name('route_service.py'))"),("'/weights/model'","os.environ['STUDY_MODEL']"),("os.getenv('MODAL_REGION')","'us-east-1'"),
            ("            rate=.5","            if ci in json.loads(os.environ['PRIOR_INDICES']): continue\n            if (OUT/f'cell-{ci:02}.json').exists(): continue\n            rate=.5"),
            ("{'cells':len(cases)}","{'expected': len(cases), 'aws_cells': len(list(OUT.glob('cell-*.json'))), 'prior_indices':json.loads(os.environ['PRIOR_INDICES'])}")]}
    lineage = {}
    for name, changes in replacements.items():
        original = (study/name).read_text()
        text = original
        for old,new in changes:
            if text.count(old)!=1: raise ValueError(f"Unexpected source in {name}: {old}")
            text=text.replace(old,new)
        (adapted/name).write_text(text)
        lineage[name]={"original_sha256":hashlib.sha256(original.encode()).hexdigest(),"adapted_sha256":hashlib.sha256(text.encode()).hexdigest()}
    write_json(adapted/"sources.json",lineage)

def wait_runtime():
    for _ in range(240):
        if (root/"checkpoints/native-gpu-ready").exists() and (root/"checkpoints/full-model-ready").exists(): return
        time.sleep(10)
    raise RuntimeError("Timed out waiting for GPU environment; see logs/native-vllm.log")

def run(output, args, env, tag, expected=0):
    output.mkdir(parents=True,exist_ok=True)
    env.update(STUDY_OUTPUT=str(output),STUDY_MODEL=str(root/"weights/model"),PYTHONPATH=str(adapted),
               HF_HUB_OFFLINE="1",VLLM_USE_V1="1",PYTHONUNBUFFERED="1",XDG_CACHE_HOME=str(root/".cache"),TMPDIR=str(root/".pip-tmp"))
    path = logs/f"{tag}.log"
    with path.open("ab") as log:
        code=subprocess.run([str(python),*args],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    with (output/"phase-exits.jsonl").open("a") as f: print(json.dumps({"phase":tag,"unix":time.time(),"exit":code}),file=f)
    if code!=expected: raise RuntimeError(f"{tag} exit {code}; inspect {path.name}")

def e5():
    output=root/"runs/e5-native"
    output.mkdir(exist_ok=True)
    if (output/"verification.json").exists(): return
    if not (output/"interrupt.json").exists():
        run(output,[str(adapted/"reproduce_private.py"),"interrupt"],os.environ.copy(),"e5-native-interrupt",75)
    if not (output/"interrupt.json").exists(): raise RuntimeError("Missing interrupt checkpoint")
    run(output,[str(adapted/"reproduce_private.py"),"resume"],os.environ.copy(),"e5-native-resume")
    if not (output/"verification.json").exists(): raise RuntimeError("Missing reproduction receipt")

def e4():
    import random,itertools
    from study_peer_client import Peer
    peer=Peer()
    prior=json.loads((study/"e4-prior-index.json").read_text())
    for mode in ("ordinary","constrained"):
        shape=peer.command("shape",mode="ordinary" if mode=="ordinary" else "fault")
        for rep in range(3):
            output=root/"runs"/f"e4-{mode}-{rep}"
            output.mkdir(exist_ok=True)
            if (output/"complete.json").exists(): continue
            cases=list(itertools.product([4],["dense","cascade"],["normal","burst","slow","unavailable_once","middleware"]))
            random.Random(812+rep).shuffle(cases)
            indices=[]
            for r in prior:
                if f"-{mode}-" in r["source"] and r["rep"]==rep:
                    idx=cases.index((r["n"],r["method"],r["scenario"]))
                    assert idx==int(r["source"][-7:-5]) and r["offered"]==32
                    indices.append(idx)
            env=dict(os.environ,LINK_MODE=mode,RELAY_URL=peer.urls["8001"],RELAY_SECRET=peer.data,PRIOR_INDICES=json.dumps(indices))
            write_json(output/"cohort.json",{"provider":"AWS us-east-1 to Modal us-west","peer_id":peer.ident,"qdisc":shape,"prior_indices":indices})
            run(output,[str(adapted/"fault_panel.py"),"0",str(rep)],env,f"fault-{mode}-{rep}")
            assert len(list(output.glob("cell-*.json")))+len(indices)==len(cases)

if __name__=="__main__":
    name=sys.argv[1]
    if name not in ("e4","e5"): raise SystemExit("Use e4 or e5")
    with (root/"runs"/(name+"-native.lock")).open("w") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        wait_runtime()
        with (root/"runs/gpu.lock").open("w") as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            (e5 if name=="e5" else e4)()
