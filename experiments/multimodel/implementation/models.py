from scope_l40s import assigned
import concurrent.futures as cf
import contextlib
import itertools
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from common import DATA,MODELS,OUT,ROOT,STUDY,accepted,attempt,cells,commit,directory,done,plan,read,save,sha

def weights(model):
    import torch,vllm
    from huggingface_hub import HfApi,snapshot_download
    if not torch.cuda.is_available() or "L40S" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The continuation requires an actual NVIDIA L40S.")
    name=MODELS[model]; p=OUT/"models"/(model+".json")
    revision=read(p)["revision"] if p.exists() else read(DATA/"revisions.json").get(model)
    if not revision: revision=HfApi().model_info(name).sha
    current=dict(model=name,revision=revision,gpu=torch.cuda.get_device_name(0),gpu_bytes=torch.cuda.get_device_properties(0).total_memory,vllm=vllm.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,dtype="bfloat16",gpu_memory_utilization=.9)
    if p.exists() and read(p)!=current:raise RuntimeError("GPU, model or runtime changed. Select a fresh results directory.")
    save(p,current)
    path=snapshot_download(name,revision=revision,allow_patterns=["*.json","*.safetensors","*.txt","*.model","*.jinja"])
    return name,path
def idle_port(port):
    with socket.socket() as s:s.bind(("127.0.0.1",port))
@contextlib.contextmanager
def service(cmd,log):
    with log.open("ab") as f:
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
@contextlib.contextmanager
def server(model,work):
    name,path=weights(model);idle_port(8010)
    cmd=[sys.executable,"-m","vllm.entrypoints.openai.api_server","--host","127.0.0.1","--port","8010","--model",path,"--served-model-name",name,"--dtype","bfloat16","--max-model-len","8192","--gpu-memory-utilization",".90","--enforce-eager","--disable-log-requests","--no-enable-prefix-caching"]
    with service(cmd,work/"server.log") as proc:
        until=time.monotonic()+2700
        while True:
            if proc.poll() is not None:raise RuntimeError(f"Model server exited {proc.returncode}. See {work/'server.log'}")
            if time.monotonic()>until:raise TimeoutError("45-minute model startup limit. See "+str(work/"server.log"))
            try:
                with urllib.request.urlopen("http://127.0.0.1:8010/health",timeout=2):break
            except OSError:time.sleep(2)
        yield
def run_live(stage,model,peer,repetition):
    import live_panel,fault_panel
    panel=fault_panel if stage=="e4" else live_panel
    work=attempt(stage,model)
    os.environ.update(AR_MODEL=MODELS[model],RELAY_URL=peer.base+"/echo",RELAY_SECRET=peer.token,REQUESTS_CA_BUNDLE=str(peer.ca))
    with contextlib.ExitStack() as stack:
        stack.enter_context(server(model,work))
        if stage=="e4":
            idle_port(8011)
            stack.enter_context(service([sys.executable,str(STUDY/"route_service.py")],work/"route.log"))
        for mode,rep in itertools.product(("ordinary","constrained"),(repetition,)):
            cases=cells(stage,rep)
            if all(k not in assigned(stage) or done(stage,model,k) for k in (f"{mode}/{rep}/cell-{i:02d}" for i in range(len(cases)))):continue
            shape=peer.shape("ordinary" if mode=="ordinary" else "live")
            panel.SCENARIO="normal"
            panel.exchange("warmup");panel.infer((0,"Write FINAL: A.",17))
            cal=work/f"relay-{mode}-{rep}.json"
            save(cal,dict(rtt_s=[panel.exchange("probe")[1]["rpc_s"] for _ in range(30)],qdisc=shape,mode=mode,rep=rep,peer=peer.ident))
            for i,(n,method,condition) in enumerate(cases):
                key=f"{mode}/{rep}/cell-{i:02d}"
                if key not in assigned(stage) or done(stage,model,key):continue
                rate=.5 if stage=="e4" else condition
                panel.SCENARIO=condition if stage=="e4" else "normal"
                events=[];pending={}
                def harvest():
                    for fut in list(pending):
                        if fut.done():
                            idx=pending.pop(fut)
                            try:events.append(fut.result())
                            except Exception as exc:events.append(dict(idx=idx,error=repr(exc)))
                zero=time.monotonic()+.1
                with cf.ThreadPoolExecutor(max_workers=8) as pool:
                    for idx in range(round(rate*64)):
                        due=zero+(int(idx/8)*16 if panel.SCENARIO=="burst" else idx/rate)
                        time.sleep(max(0,due-time.monotonic()));harvest()
                        if len(pending)>=8:events.append(dict(idx=idx,dropped=True))
                        else:pending[pool.submit(panel.question,idx%48,n,method,due,idx)]=idx
                    cf.wait(pending);harvest()
                p=work/(key+".json")
                assert sorted(e["idx"] for e in events)==list(range(round(rate*64)))
                save(p,dict(method=method,n=n,rate=rate,scenario=panel.SCENARIO,rep=rep,mode=mode,events=events,offered=len(events)))
                metrics=p.with_suffix(".prom")
                with urllib.request.urlopen("http://127.0.0.1:8010/metrics",timeout=10) as res:metrics.write_bytes(res.read())
                if not any("finish" in e for e in events):
                    panel.exchange("post-window health")
                    panel.infer((0,"Write FINAL: A.",17))
                commit(stage,model,key,[p,metrics,cal],peer=peer.ident)
                print(stage,model,key,flush=True)
def offline(stage,model):
    import private_quality as pq
    from vllm import LLM
    name,path=weights(model)
    work=attempt(stage,model)
    engine=LLM(model=path,max_model_len=4096,gpu_memory_utilization=.90,enforce_eager=True,enable_prefix_caching=False,dtype="bfloat16")
    tok=engine.get_tokenizer()
    keys=[k for k in plan(stage,model) if k in assigned(stage)]
    if stage=="e3":random.Random(817).shuffle(keys)
    marker=directory(stage,model)/"interruption.json"
    def first_hashes():
        return {key:sha(OUT/read(accepted("e5",model,key))["files"][0]["path"]) for key in keys[:2]}
    if stage=="e5" and marker.exists() and first_hashes()!=read(marker):raise ValueError("Interrupted E5 rows changed")
    if stage=="e5" and not marker.exists() and all(done(stage,model,k) for k in keys[:2]):
        save(marker,first_hashes())
        return 75
    for key in keys:
        if done(stage,model,key):continue
        q,s,m=key.split("-",2)
        extra={}
        if stage=="e5" and not done("e3",model,key):raise ValueError("Missing same-model E3 reference: "+key)
        row=pq.trial(engine,tok,int(q),4,int(s),m)
        if len(row["initial"])!=4 or len(row["revised"])!=4:raise ValueError("Incomplete two-round inference")
        p=work/(key+".json");save(p,row)
        if stage=="e5":
            ref=read(accepted("e3",model,key))["files"][0]
            first=read(OUT/ref["path"])
            extra=dict(match=first["vote"]["selected_answer"]==row["vote"]["selected_answer"],reference_sha256=ref["sha256"])
        commit(stage,model,key,[p],**extra)
        if stage=="e5" and key==keys[1] and not marker.exists():
            save(marker,first_hashes());return 75
    return 0
if __name__=="__main__":
    sys.exit(offline(sys.argv[1],sys.argv[2]))
