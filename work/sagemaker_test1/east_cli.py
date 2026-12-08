"""Notebook and terminal entry point for the same-region study."""
import fcntl
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
REGION="us-east-1"
def read(p): return json.loads(p.read_text())
def tasks(rep):
    data=read(ROOT/"study/transport_input.json")
    return {t["task_id"] for t in data["tasks"] if t["repetition"]==rep}

def status(verify=False):
    transport=ROOT/"runs/transport"
    total_cells=total_cases=0
    for rep in range(3):
        expected=tasks(rep)
        assert len(expected)==30
        count=0
        for tid in expected:
            path=transport/("accepted-"+tid+".json")
            if not path.exists():continue
            r=read(path)
            assert r["task"]==tid and r["cohort"]=="AWS us-east-1 to us-east-1"
            if verify:
                work=transport/r["attempt"]
                validation=read(work/"validation.json")
                metrics=read(work/tid/"metrics.json")
                assert validation["passed"] and validation["peer"]==r["peer"] and metrics["scheduled"]>=1000 and not metrics["unfinished"]
                wire=r["capture"]
                cap=ROOT/"runs/captures"/r["peer"]/wire["path"]
                digest=hashlib.sha256()
                with cap.open("rb") as f:
                    for block in iter(lambda:f.read(1048576),b""):digest.update(block)
                assert cap.stat().st_size==wire["bytes"] and digest.hexdigest()==wire["sha256"]
            count+=1
        cells=0
        for mode in ("ordinary","constrained"):
            directory=ROOT/"runs"/f"e4-{mode}-{rep}"
            cases=list(itertools.product([4],["dense","cascade"],["normal","burst","slow","unavailable_once","middleware"]))
            random.Random(812+rep).shuffle(cases)
            for idx,(n,method,scenario) in enumerate(cases):
                p=directory/f"cell-{idx:02}.json"
                if p.exists():
                    row=read(p)
                    assert (row["n"],row["method"],row["scenario"],row["rep"])==(n,method,scenario,rep) and len(row["events"])==row["offered"]==32
                    cells+=1
            if verify: assert read(directory/"complete.json")["cells"]==10
        print(f"Repetition {rep+1}: E4 {cells}/20; transport {count}/30.")
        total_cells+=cells;total_cases+=count
    return total_cells,total_cases

def busy():
    with (BASE/"runs/network-controller.lock").open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False

def check():
    import ssl
    from ec2_study import ec2,probe,dry,tags
    meta=read(Path("/opt/ml/metadata/resource-metadata.json"))
    assert meta["ResourceArn"]=="arn:aws:sagemaker:us-east-1:221556121229:notebook-instance/test1"
    subnet,ami=probe()
    print("Receiver region",REGION,"subnet",subnet["SubnetId"],"AZ",subnet["AvailabilityZone"],flush=True)
    reservations=ec2.describe_instances(Filters=[{"Name":"tag:Name","Values":["AgentRoute-test1-east-peer"]},{"Name":"instance-state-name","Values":["running","pending","stopped","stopping","shutting-down"]}])["Reservations"]
    peers=[(i["InstanceId"],i["State"]["Name"]) for r in reservations for i in r["Instances"]]
    if peers:raise RuntimeError("Earlier east peer requires inspection before relaunch: "+str(peers))
    dry(ec2.run_instances,ImageId=ami,InstanceType="c6i.large",MinCount=1,MaxCount=1,NetworkInterfaces=[dict(DeviceIndex=0,SubnetId=subnet["SubnetId"],AssociatePublicIpAddress=True,DeleteOnTermination=True)],MetadataOptions={"HttpTokens":"required"},TagSpecifications=tags("instance","preflight"))
    dry(ec2.create_security_group,GroupName="agentroute-east-preflight",Description="Permission test",VpcId=subnet["VpcId"],TagSpecifications=tags("security-group","preflight"))
    image="vllm/vllm-openai:v0.8.5"
    env=dict(os.environ,DOCKER_HOST="unix://"+str(BASE/".containers/socket"))
    observed=subprocess.check_output(["docker","image","inspect",image,"--format","{{.Id}}"],env=env,text=True).strip()
    assert observed==(BASE/"checkpoints/frozen-image-ready").read_text().strip()
    cert=Path(ssl.get_default_verify_paths().cafile).resolve(strict=True)
    subprocess.run(["docker","run","--rm","--gpus","all","--network","none","--user",f"{os.getuid()}:{os.getgid()}","-v",str(BASE/"study")+":/study:ro","-v",str(cert)+":/tmp/ec2-peer-ca.pem:ro","--entrypoint","python3",image,"-c","import ssl,torch; ssl.create_default_context(cafile='/tmp/ec2-peer-ca.pem'); assert torch.cuda.is_available()"],check=True,env=env)
    subprocess.run(["docker","--host","unix:///var/run/docker.sock","run","--rm","--network","agentroute-transport-east","--cap-add=NET_ADMIN","agentroute-test1-transport:1","sh","-ec","tc qdisc replace dev eth0 root netem delay 25ms rate 10mbit; tc qdisc show dev eth0"],check=True)
    assert list((BASE/"weights/model").glob("*.safetensors"))
    print("East-region preflight passed.",flush=True)

def main():
    action=sys.argv[1]
    cells,cases=status(action=="verify")
    active=busy()
    print(f"Same-region totals: E4 {cells}/60. Physical transport {cases}/90. Shared network lock held: {active}.",flush=True)
    journals=list((ROOT/"runs/transport").glob("attempt-*/*/events.jsonl"))
    if journals:
        recent=max(journals,key=lambda x:x.stat().st_mtime)
        with recent.open("rb") as f: print("Latest transport journal:",recent.parent.name,"events:",sum(1 for _ in f))
    if action=="verify":
        if (cells,cases)!=(60,90):raise SystemExit("Panel incomplete")
        print("Completed evidence and receiver-side capture hashes verified.")
    elif action=="check":check()
    elif action=="start":
        if active: print("An existing controller owns the shared lock. Run start again after it exits."); return
        if (cells,cases)==(60,90):return
        check()
        path=ROOT/"logs"/("controller-"+str(time.time_ns())+".log")
        with path.open("ab") as f:
            p=subprocess.Popen([sys.executable,"-u",str(ROOT/"ec2_study.py")],cwd=ROOT,start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        print("Submitted PID",p.pid,"log",path)
    elif action!="status": raise ValueError(action)
if __name__=="__main__":
    try:main()
    except Exception as exc:raise SystemExit(type(exc).__name__+": "+str(exc).split("Encoded authorization failure message")[0])
