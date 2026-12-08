"""Build the disjoint resume manifest and stage narrowly adapted copies of the frozen runner."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LOCAL=ROOT/"outputs/agentroute_l40s"
BUNDLE=ROOT/"outputs/agentroute_a100/AgentRoute_A100"
STAGED=LOCAL/"runtime"
STAGED.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(BUNDLE/"runner"))
from common import MODELS,plan,read,save,sha

def build_plan():
    previous=read(LOCAL/"prior-keys.json")
    seen={}
    for shard in previous["shards"].values():
        for stage,keys in shard["stages"].items():
            used=seen.setdefault((stage,shard["model"]),set())
            if used.intersection(keys):raise ValueError("Duplicate previous receipts")
            used.update(keys)
    jobs={}
    def add(label,kind,model,rep,targets,methods=None):
        primary={s:[k for k in ks if k not in seen.get((s,model),set())] for s,ks in targets.items()}
        if not any(primary.values()):return
        jobs[label]=dict(kind=kind,model=model,rep=rep,targets=primary,methods=methods or [],reference_only={})
    transport=read(BUNDLE/"inputs/transport_input.json")
    for rep in range(3):
        add(f"transport-{rep}","transport","shared",rep,{"transport":[x["task_id"] for x in transport["tasks"] if x["repetition"]==rep]})
        for model in MODELS:
            for s in ("e4","live"):
                if s=="live" and model=="1.7B":continue
                add(f"{s}-{model.lower()}-{rep}",s,model,rep,{s:[k for k in plan(s,model) if k.split("/")[1]==str(rep)]})
    held=read(BUNDLE/"inputs/heldout-plan.json")
    order=list(dict.fromkeys(t["method"] for t in held))
    for model in ("8B","14B"):
        add("quality-"+model.lower(),"quality",model,0,{s:plan(s,model) for s in ("e3","e5")})
        label="quality-"+model.lower()
        if label in jobs:
            # E5 needs an E3 reference on the same accelerator. Preserve fresh
            # cross-hardware overlaps as reference-only, outside the primary tally.
            jobs[label]["reference_only"]["e3"]=[k for k in jobs[label]["targets"]["e5"] if k in seen["e3",model]]
        groups={"core":[m for m in order if m not in ("card","agentnet","safesieve","selforg","selforg_original","dense")],
                "dense":["dense"],"safesieve":["safesieve"],"card":["card"],"selforg":["selforg","selforg_original"],"agentnet":["agentnet"]}
        for group,methods in groups.items():
            add(f"held-{model.lower()}-{group}","heldout",model,0,{"heldout":[t["task_id"] for t in held if t["method"] in methods]},methods)
    triples=[(s,j["model"],k) for j in jobs.values() for s,ks in j["targets"].items() for k in ks]
    if len(triples)!=len(set(triples)) or len(triples)+previous["accepted"]!=5930:raise ValueError("Incomplete or overlapping partition")
    for s,m,k in triples:
        if k in seen.get((s,m),set()):raise ValueError("Previous cell assigned again")
    result=dict(hardware="NVIDIA L40S",workspace="hinacookingdo",previous=previous["accepted"],remaining=len(triples),expected=5930,prior_keys_sha256=sha(LOCAL/"prior-keys.json"),jobs=jobs)
    save(LOCAL/"PLAN.json",result)
    print(len(jobs),"shards",len(triples),"pending; reference-only checks",sum(len(v) for j in jobs.values() for v in j["reference_only"].values()))
def adapt(name,edits):
    p=BUNDLE/"runner"/name
    source=p.read_text(encoding="utf8")
    for old,new in edits:
        if source.count(old)!=1:raise ValueError("Unexpected frozen source "+name+": "+old)
        source=source.replace(old,new)
    dst=STAGED/name;dst.write_text(source,encoding="utf8")
def main():
    build_plan()
    expected=read(BUNDLE/"PACKAGE_SHA256.json")
    for key in ("runner/models.py","runner/heldout.py","runner/network.py","runner/common.py","inputs/heldout-plan.json","inputs/transport_input.json","inputs/revisions.json"):
        assert sha(BUNDLE/key)==expected[key],key
    adapt("models.py",[
        ('import concurrent.futures as cf','from scope_l40s import assigned\nimport concurrent.futures as cf'),
        ('or "A100" not in torch.cuda.get_device_name(0)','or "L40S" not in torch.cuda.get_device_name(0)'),
        ('Select the NVIDIA A100 kernel/runtime and run the GPU preflight.','The continuation requires an actual NVIDIA L40S.'),
        ('if done(stage,model,key):continue\n                rate=','if key not in assigned(stage) or done(stage,model,key):continue\n                rate='),
        ('if all(done(stage,model,f"{mode}/{rep}/cell-{i:02d}") for i in range(len(cases)))','if all(k not in assigned(stage) or done(stage,model,k) for k in (f"{mode}/{rep}/cell-{i:02d}" for i in range(len(cases))))'),
        ('keys=plan(stage,model)','keys=[k for k in plan(stage,model) if k in assigned(stage)]')])
    adapt("network.py",[('import contextlib','from scope_l40s import assigned\nimport contextlib'),('if done("transport","shared",key):continue','if key not in assigned("transport") or done("transport","shared",key):continue')])
    adapt("heldout.py",[('import os','from scope_l40s import assigned\nimport os'),('if t["method"]==method and not done','if t["method"]==method and t["task_id"] in assigned("heldout") and not done')])
    for src in ("panel_worker.py",):
        shutil.copyfile(ROOT/"work/modal_a100"/src,STAGED/src)
    for src in ("scope_l40s.py","run_worker.py"):
        shutil.copyfile(HERE/src,STAGED/src)
    save(STAGED/"source-map.json",{n:{"frozen":expected["runner/"+n],"adapted":sha(STAGED/n)} for n in ("network.py","models.py","heldout.py")})
if __name__=="__main__":main()

