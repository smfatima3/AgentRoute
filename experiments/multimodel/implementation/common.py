import hashlib
import itertools
import json
import os
import random
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "inputs"
STUDY = ROOT / "study"
OUT = Path(os.environ.get("AGENTROUTE_RESULTS",ROOT/"results")).expanduser().resolve()
MODELS = {"1.7B":"Qwen/Qwen3-1.7B","8B":"Qwen/Qwen3-8B","14B":"Qwen/Qwen3-14B"}
METHODS = ["cascade","dense","no_comm","random_matched","no_dissent_filter","no_grouping","centralized"]
SEEDS = [17,29,43]
MODES = ["ordinary","constrained"]
STAGES = ["transport","e4","e3","e5","heldout","live"]
sys.path.insert(0,str(STUDY))
def read(path):
    return json.loads(Path(path).read_bytes())
def save(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("w",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def plan(stage,model=None):
    if stage=="transport": return [x["task_id"] for x in read(DATA/"transport_input.json")["tasks"]]
    if stage=="e3": return [f"{q}-{s}-{m}" for q,s,m in itertools.product(range(48),SEEDS,METHODS)]
    if stage=="e5": return [f"{q}-17-{m}" for q,m in itertools.product(range(4),("cascade","dense","no_comm"))]
    if stage=="heldout":return [t["task_id"] for t in read(DATA/"heldout-plan.json")]
    count={"e4":10,"live":45}[stage]
    return [f"{mode}/{rep}/cell-{i:02d}" for mode,rep,i in itertools.product(MODES,range(3),range(count))]
def cells(stage,rep):
    if stage=="e4": items=list(itertools.product([4],["dense","cascade"],["normal","burst","slow","unavailable_once","middleware"]))
    else: items=list(itertools.product([4,8,16],["dense","no_comm","cascade","random_matched","centralized"],[.125,.5,2]))
    random.Random(812+rep).shuffle(items)
    return items
def panels():
    yield "transport","shared"
    for model in MODELS:
        yield "e4",model
        if model!="1.7B":
            for stage in ("e3","e5","heldout","live"):yield stage,model
def directory(stage,model):return OUT/"runs"/model/stage
def accepted(stage,model,key):
    return directory(stage,model)/"accepted"/(key+".json")
def verify_receipt(path,deep=False):
    row=read(path)
    if not row["files"]:raise ValueError("Empty receipt "+str(path))
    for item in row["files"]:
        p=(OUT/item["path"]).resolve()
        if not p.is_relative_to(OUT) or not p.is_file() or p.stat().st_size!=item["bytes"] or (deep and sha(p)!=item["sha256"]):
            raise ValueError("Evidence mismatch: "+str(p))
    if path.resolve()!=accepted(row["stage"],row["model"],row["key"]).resolve():raise ValueError("Receipt identity mismatch")
    return row
def done(stage,model,key):
    p=accepted(stage,model,key)
    if not p.exists():return False
    verify_receipt(p)
    return True
def commit(stage,model,key,paths,**extra):
    receipt=accepted(stage,model,key)
    if receipt.exists():raise RuntimeError("Duplicate receipt "+key)
    files=[dict(path=p.resolve().relative_to(OUT).as_posix(),sha256=sha(p),bytes=p.stat().st_size) for p in paths]
    save(receipt,dict(stage=stage,model=model,key=key,files=files,**extra))
def attempt(stage,model):
    path=directory(stage,model)/"attempts"/uuid.uuid4().hex
    path.mkdir(parents=True)
    return path
def tally(deep=False):
    result={}
    for stage,model in panels():
        expected=set(plan(stage,model))
        closed=set()
        base=directory(stage,model)/"accepted"
        for p in base.rglob("*.json"):
            r=verify_receipt(p,deep)
            if r["key"] not in expected:raise ValueError("Unplanned "+str(p))
            closed.add(r["key"])
        result[f"{model}/{stage}"]={"accepted":len(closed),"expected":len(expected),"missing":sorted(expected-closed)}
    return result
