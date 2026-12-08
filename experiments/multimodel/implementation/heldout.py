"""Frozen held-out panel, with independent model-specific baseline fitting and ledgers."""
from scope_l40s import assigned
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from common import DATA,MODELS,OUT,ROOT,STUDY,accepted,attempt,commit,directory,done,read,save,sha

def upstream_repo(name):
    from agentroute.jobs import verify_upstream
    dest=OUT/"dependencies"/"upstream"
    repo=dest/name
    head=read(STUDY/"configs/upstream.json")[name]["commit"]
    if not (repo/".git"/"index").exists():
        repo.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","init","-q",str(repo)],check=True)
        with zipfile.ZipFile(DATA/"upstream-objects.zip") as z:
            for member in z.namelist():
                if member.startswith(name+"/"):
                    target=repo/".git"/member.split("/",1)[1]
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(member))
        subprocess.run(["git","-C",str(repo),"checkout","--detach",head],check=True)
    verify_upstream(name,dest)
    return dest

def run(model,method):
    from agentroute.jobs import set_seed,resources,checkpoint_load
    from agentroute.runtime import Runtime,run_cascade,public_task
    from agentroute.evaluation import score_text
    from telemetry import resolved_config,policy_overlay,self_consistency,selforg_original
    import torch
    torch.set_num_threads(4)
    name=MODELS[model];url="http://127.0.0.1:8010/v1"
    base=read(STUDY/"configs/compact.json")
    train_cfg=read(STUDY/"configs/study.json")
    train_cfg["optional_models"]=[name]
    base["models"]=[name]
    mf=read(DATA/"manifest.json")
    mf["models"][name]=read(OUT/"models"/(model+".json"))["revision"]
    targets=[t for t in read(DATA/"heldout-plan.json") if t["method"]==method and t["task_id"] in assigned("heldout") and not done("heldout",model,t["task_id"])]
    if not targets:return
    work=attempt("heldout",model)
    real_method="selforg" if method=="selforg_original" else method
    external=real_method in ("safesieve","card","agentnet","selforg")
    upstream=upstream_repo(real_method) if external else None
    tok,emb=resources(base,mf,name,with_embedding=external)
    fitted=real_method in ("safesieve","card","agentnet")
    settings=work/"fit-config.json";save(settings,train_cfg)
    if fitted:
        fitroot=directory("heldout",model)/"fits"/method;pointer=fitroot/"accepted.json"
        if not pointer.exists():
            train=work/"train-data";(train/"mmlu").mkdir(parents=True)
            shutil.copyfile(DATA/"mmlu/train.jsonl",train/"mmlu/train.jsonl")
            save(train/"manifest.json",mf)
            cp=work/"fit"
            subprocess.run([sys.executable,str(STUDY/"scripts/fit.py"),"--method",method,"--model",name,"--dataset","mmlu","--base-url",url,"--config",str(settings),"--data",str(train),"--upstream",str(upstream),"--output",str(cp)],check=True)
            file=cp/("checkpoint.pkl" if method=="agentnet" else "checkpoint.pt")
            meta=read(file.with_suffix(".json"))
            if meta["checkpoint_sha256"]!=sha(file) or meta["model"]!=name:raise ValueError("Fit output mismatch")
            save(pointer,dict(path=str(file.relative_to(OUT)),sha256=sha(file)))
        file=OUT/read(pointer)["path"]
        if sha(file)!=read(pointer)["sha256"]:raise ValueError("Fitted state changed")
    rows={}
    for dataset in ("mmlu","bbh"):
        import json
        rows[dataset]={r["id"]:r for r in map(json.loads,(DATA/dataset/"test.jsonl").read_text().splitlines())}
    init=Runtime(resolved_config(base,targets[0]),name,mf["models"][name],url,tok,emb,targets[0]["seed"],"initialization")
    adapter=state=None
    if fitted:
        set_seed(targets[0]["seed"])
        if method=="agentnet":
            from agentroute.agentnet_adapter import AgentNetAdapter,load_encoder
            adapter=AgentNetAdapter(init,upstream,load_encoder(mf["models"]["BAAI/bge-large-en-v1.5"]),work/"native")
        else:
            from agentroute.graph_adapters import GraphAdapter
            adapter=GraphAdapter(method,init,upstream)
        state,_=checkpoint_load(file,method,name,train_cfg,mf)
    for t in targets:
        key=t["task_id"];row=rows[t["dataset"]][t["question_id"]];set_seed(t["seed"])
        rt=Runtime(resolved_config(base,t),name,mf["models"][name],url,tok,emb,t["seed"],row["id"])
        p=work/key;p.mkdir()
        rt.attach_budget(None,key,t["group"],p/"journal.jsonl")
        result=dict(task=t,model=name,revision=mf["models"][name],status="error")
        try:
            task=public_task(row)
            with policy_overlay(method):
                if adapter:
                    adapter.restore(state);answer=adapter.predict(rt,task)
                    if isinstance(answer,tuple):answer=answer[0]
                elif method=="selforg":
                    from agentroute.selforg_adapter import run as predict
                    answer=predict(rt,task,upstream)
                elif method=="selforg_original":answer=selforg_original(rt,task,upstream)
                elif method=="self_consistency":answer=self_consistency(rt,task,t["token_budget"])
                else:answer=run_cascade(rt,task,method)
            result.update(score_text(answer,row),final_text=answer)
            if not rt.ledger or any(x["status"]!="ok" for x in rt.ledger):raise RuntimeError("Incomplete inference ledger")
            result["status"]="ok"
        except RuntimeError as exc:
            if str(exc)!="AgentNet per-query call ceiling exceeded":raise
            result.update(status="protocol_timeout",quality=0,format_ok=False)
        finally:
            result.update(rt.summary());save(p/"raw.json",result)
        commit("heldout",model,key,[p/"raw.json",p/"journal.jsonl"])
if __name__=="__main__":run(*sys.argv[1:])
