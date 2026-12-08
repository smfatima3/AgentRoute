"""Operator commands for the prepared test1 cross-region experiment."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT/"runs"
ROLE = "AmazonSageMaker-ExecutionRole-20260123T101297"
NAME = "AgentRoute-test1-receiver"
WEST = "us-west-2"

def read(path):
    return json.loads(Path(path).read_text())

def locked():
    with (RUNS/"network-controller.lock").open("a") as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False

def progress(verify=False):
    design = {r["task_id"] for r in read(ROOT/"study/transport_input.json")["tasks"]}
    prior = {key for group in read(ROOT/"AWS_TRANSPORT_INVENTORY.json") for key in group["ids"]}
    receipts = list((RUNS/"transport").glob("accepted-*.json"))
    accepted = set()
    for file in receipts:
        rec = read(file)
        key = rec["task"]
        if file.name!="accepted-"+key+".json" or key in accepted or key in prior or key not in design:
            raise ValueError("Invalid transport receipt "+file.name)
        accepted.add(key)
        if verify:
            base=RUNS/"transport"/rec["attempt"]
            metrics=read(base/key/"metrics.json")
            if metrics["unfinished"] or metrics["scheduled"]<1000 or not read(base/"validation.json")["passed"]: raise ValueError(str(file))
            wire=rec["capture"]
            capture=RUNS/"west-captures"/rec["peer"]/wire["path"]
            with capture.open("rb") as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
            if h.hexdigest()!=wire["sha256"]: raise ValueError("Capture hash mismatch: "+str(capture))
    previous = read(ROOT/"study/e4-prior-index.json")
    prior_faults={(mode,r["rep"],r["method"],r["scenario"]) for r in previous for mode in ("ordinary","constrained") if "-"+mode+"-" in r["source"]}
    faults=set()
    for p in RUNS.glob("e4-frozen-*/cell-*.json"):
        r=read(p); mode=p.parent.name.split("-")[-2]
        key=mode,r["rep"],r["method"],r["scenario"]
        if key in faults|prior_faults or r["rep"]!=int(p.parent.name.split("-")[-1]) or mode not in ("ordinary","constrained") or r["rep"] not in range(3) or r["method"] not in ("dense","cascade") or r["scenario"] not in ("normal","burst","slow","unavailable_once","middleware") or len(r["events"])!=r["offered"] or r["offered"]!=32: raise ValueError(str(p))
        faults.add(key)
    assert len(prior_faults)==4 and len(prior)==48 and len(design)==90
    receipt=read(RUNS/"e5-frozen/verification.json")
    repeats=receipt["results"]
    assert receipt["distinct_repeat_records"]==len(repeats)==12 and receipt["interrupted_records_preserved"]
    print(f"E4: 4 prior + {len(faults)} AWS / 60. Transport: 48 prior + {len(accepted)} AWS / 90.")
    print(f"E5: {sum(x['match_answer'] for x in repeats)}/12 repeat answers agree. Network controller active: {locked()}")
    if (ROOT/"checkpoints/LATEST.json").exists(): print("Latest checkpoint:",read(ROOT/"checkpoints/LATEST.json"))
    return len(faults)==56 and len(accepted)==42

def preflight():
    import boto3
    from ec2_study import ec2,probe,dry,tags
    # This resource metadata file identifies the actual classic notebook instance.
    meta=read("/opt/ml/metadata/resource-metadata.json")
    if meta.get("ResourceArn")!="arn:aws:sagemaker:us-east-1:221556121229:notebook-instance/test1": raise RuntimeError("Expected the us-east-1 test1 notebook. Found "+str(meta.get("ResourceArn")))
    subnet,ami=probe()
    print("Sender:",meta["ResourceArn"],"Receiver:",WEST,subnet["SubnetId"],ami,flush=True)
    leftovers=ec2.describe_instances(Filters=[{"Name":"tag:Name","Values":[NAME]},{"Name":"instance-state-name","Values":["pending","running","stopping","stopped","shutting-down"]}])
    ids=[(i["InstanceId"],i["State"]["Name"]) for r in leftovers["Reservations"] for i in r["Instances"]]
    if ids: raise RuntimeError("Prior receiver still present. Check its evidence and ledger before creating another: "+str(ids))
    groups=ec2.describe_security_groups(Filters=[{"Name":"tag:Name","Values":[NAME]}])["SecurityGroups"]
    if groups: print("Existing tagged security groups to inspect:",[g["GroupId"] for g in groups])
    print("Checking launch, tags and security-group creation with AWS DryRun.",flush=True)
    dry(ec2.run_instances,ImageId=ami,InstanceType="c6i.large",MinCount=1,MaxCount=1,
        NetworkInterfaces=[dict(DeviceIndex=0,SubnetId=subnet["SubnetId"],AssociatePublicIpAddress=True,DeleteOnTermination=True)],
        MetadataOptions={"HttpTokens":"required"},TagSpecifications=tags("instance","preflight"))
    dry(ec2.create_security_group,GroupName="agentroute-preflight",Description="Permission test",VpcId=subnet["VpcId"],TagSpecifications=tags("security-group","preflight"))
    out=ROOT/"outputs/agentroute_five_experiments"
    subprocess.run([sys.executable,"work/five_experiments/summarize_live_panel.py"],check=True)
    assert read(out/"E12_LIVE_PAIRED.json")==read("E12_LIVE_PAIRED.json") and read("E12_LIVE_PAIRED.json")["cells"]==270
    subprocess.run([sys.executable,"work/five_experiments/independent_score_audit.py"],check=True)
    audit=read(out/"E5_INDEPENDENT_SCORE_AUDIT.json")
    assert audit["raw_records_verified"]==1008 and not audit["gold_or_vote_disagreements"]
    for name in ("aws_gpu.py","study/fault_panel.py","study/physical_node.py","study/experiment3.tar.gz","weights/model/config.json"):
        if not (ROOT/name).is_file(): raise FileNotFoundError(name)
    if not list((ROOT/"weights/model").glob("*.safetensors")): raise RuntimeError("Missing model weights")
    subprocess.run(["nvidia-smi","--query-gpu=name,memory.used","--format=csv,noheader"],check=True)
    gpuenv=dict(os.environ,DOCKER_HOST="unix://"+str(ROOT/".containers/socket"))
    digest=subprocess.check_output(["docker","image","inspect","vllm/vllm-openai:v0.8.5","--format","{{.Id}}"],env=gpuenv,text=True).strip()
    assert digest==(ROOT/"checkpoints/frozen-image-ready").read_text().strip()
    # Exercise the E4 bind mounts before allocating the cross-region receiver.
    import ssl
    sample=Path(ssl.get_default_verify_paths().cafile or "/etc/pki/tls/certs/ca-bundle.crt").resolve(strict=True)
    subprocess.run(["docker","run","--rm","--network","none","--user",f"{os.getuid()}:{os.getgid()}",
                    "-v",str(ROOT/"study")+":/study:ro","-v",str(sample)+":/tmp/ec2-peer-ca.pem:ro",
                    "-e","REQUESTS_CA_BUNDLE=/tmp/ec2-peer-ca.pem","--entrypoint","python3",
                    "vllm/vllm-openai:v0.8.5","-c","import os,ssl; ssl.create_default_context(cafile=os.environ['REQUESTS_CA_BUNDLE'])"],
                   env=gpuenv,check=True)
    subprocess.run(["docker","run","--rm","--cap-add=NET_ADMIN","agentroute-test1-transport:1","sh","-ec","tc qdisc replace dev eth0 root netem delay 25ms rate 10mbit; tc qdisc show dev eth0"],check=True)
    print("Preflight passed. No EC2 receiver was created by this check.",flush=True)

def main():
    os.chdir(ROOT)
    action=sys.argv[1]
    complete=progress(verify=action=="verify")
    if action=="verify":
        if not complete: raise SystemExit("Verification incomplete. See counts above.")
        for mode in ("ordinary","constrained"):
            for rep in range(3): read(RUNS/f"e4-frozen-{mode}-{rep}/complete.json")
        read(RUNS/"transport/complete.json")
        print("All scheduled measurements have receipts and AWS wire captures passed SHA-256 checks.")
    elif action=="check": preflight()
    elif action=="start":
        if locked() or complete: return
        preflight()
        runlog=ROOT/"logs"/("cross-region-"+time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+".log")
        with runlog.open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-u","ec2_study.py"],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print("Submitted PID",proc.pid,"log",runlog,flush=True)
        time.sleep(1)
        if proc.poll() not in (None,0): raise RuntimeError("Controller exited. Inspect "+str(runlog))
    elif action!="status": raise ValueError(action)

if __name__=="__main__":
    try: main()
    except Exception as exc:
        message=str(exc).split("Encoded authorization failure message")[0]
        print(type(exc).__name__+": "+message,file=sys.stderr)
        sys.exit(1)
