"""Create, verify and retire a single receiver in us-west-2 under the SageMaker role."""
import base64, gzip, hashlib, ipaddress, json, os, secrets, subprocess, threading, time, urllib.request, ssl, uuid, fcntl
from pathlib import Path
import boto3
from botocore.exceptions import ClientError

root=Path(__file__).resolve().parent
vault=root/".aws-study-peer"
ec2=boto3.client("ec2",region_name="us-west-2")
def put(path,data):
    temp=path.with_suffix(".new")
    temp.write_text(json.dumps(data,indent=2)); temp.replace(path)
def checked(path):
    return json.loads(path.read_text())
def tags(kind,token):
    return [{"ResourceType":kind,"Tags":[{"Key":"Name","Value":"AgentRoute-test1-receiver"},{"Key":"AgentRouteAttempt","Value":token}]}]
def dry(call,**kw):
    try: call(DryRun=True,**kw)
    except ClientError as e:
        if e.response["Error"]["Code"]!="DryRunOperation": raise
def probe():
    session=boto3.client("sts").get_caller_identity()
    if session["Account"]!="221556121229" or ":assumed-role/AmazonSageMaker-ExecutionRole-20260123T101297/" not in session["Arn"]:
        raise RuntimeError("Use the test1 notebook execution role. Current identity: "+session["Arn"])
    subnets=ec2.describe_subnets(Filters=[{"Name":"default-for-az","Values":["true"]}])["Subnets"]
    if not subnets: raise RuntimeError("The west region requires a public subnet with an internet gateway")
    for subnet in sorted(subnets,key=lambda s:s["AvailabilityZone"]):
        tables=ec2.describe_route_tables(Filters=[{"Name":"vpc-id","Values":[subnet["VpcId"]]}])["RouteTables"]
        explicit=[t for t in tables if any(a.get("SubnetId")==subnet["SubnetId"] for a in t["Associations"])]
        effective=explicit or [t for t in tables if any(a.get("Main") for a in t["Associations"])]
        if subnet["AvailableIpAddressCount"] and any(r.get("DestinationCidrBlock")=="0.0.0.0/0" and r.get("GatewayId","").startswith("igw-") and r.get("State")=="active" for t in effective for r in t["Routes"]): break
    else: raise RuntimeError("No default west subnet has a free address and active IPv4 internet gateway route.")
    images=ec2.describe_images(Owners=["amazon"],Filters=[{"Name":"name","Values":["al2023-ami-2023.*-kernel-6.1-x86_64"]},{"Name":"state","Values":["available"]}])["Images"]
    if not images: raise RuntimeError("No matching Amazon Linux 2023 x86_64 AMI in us-west-2")
    ami=max(images,key=lambda s:s["CreationDate"])["ImageId"]
    return subnet,ami
def archive(peer):
    url=peer.urls["8002"]
    target=root/"runs"/"west-captures"/peer.ident
    target.mkdir(parents=True,exist_ok=True)
    files=peer.command("files")["files"]
    for name,meta in files.items():
        if Path(name).name!=name: raise ValueError(name)
        p=target/name
        if not p.exists() or p.stat().st_size!=meta["size"]:
            req=urllib.request.Request(url+"/evidence/"+name,headers={"Authorization":peer._control})
            with urllib.request.urlopen(req,context=peer.ctx,timeout=180) as r,p.with_suffix(".part").open("wb") as f:
                import shutil
                shutil.copyfileobj(r,f)
            p.with_suffix(".part").replace(p)
        h=hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
        if h.hexdigest()!=meta["sha256"]: raise ValueError("Receiver file checksum mismatch: "+name)
    put(target/"inventory.json",files)
def boot(files):
    parts=["#!/bin/bash","set -eu","shutdown -h +720","umask 077","mkdir -p /opt/ar /evidence"]
    for name,data in files.items():
        parts.append("echo "+base64.b64encode(gzip.compress(data)).decode()+" | base64 -d | gzip -d > "+name)
    parts+=["dnf -y install python3.12 tcpdump iproute-tc","modprobe sch_netem || { dnf -y install kernel-modules-extra-$(uname -r) && modprobe sch_netem; }","export STUDY_IFACE=$(ip route show default | awk '{print $5; exit}')","set -a",". /opt/ar/env","set +a","exec python3.12 /opt/ar/receiver.py"]
    raw=gzip.compress("\n".join(parts).encode())
    if len(raw)>16384: raise ValueError("EC2 bootstrap is too large")
    return raw
def run():
    from ec2_peer_client import Peer
    os.umask(0o077);vault.mkdir(mode=0o700,exist_ok=True)
    subnet,ami=probe()
    token=uuid.uuid4().hex
    directory=vault/token;directory.mkdir()
    reg={"attempt":token,"region":"us-west-2"}
    ledger=directory/"resource.json"
    put(ledger,reg)
    srcip=str(ipaddress.IPv4Address(urllib.request.urlopen("https://checkip.amazonaws.com",timeout=15).read().decode().strip()))
    data,control=secrets.token_hex(32),secrets.token_hex(32)
    cert=directory/"ca.pem"; key=directory/"tls.key"
    subprocess.run(["openssl","req","-new","-x509","-nodes","-newkey","rsa:2048","-days","2","-subj","/CN=AgentRoute study receiver","-addext","subjectAltName=DNS:*.us-west-2.compute.amazonaws.com,DNS:*.us-west-2.compute.internal","-keyout",str(key),"-out",str(cert)],check=True,stderr=subprocess.DEVNULL)
    tasks=checked(root/"study/transport_input.json")["tasks"]
    content=boot({"/opt/ar/receiver.py":(root/"ec2_receiver.py").read_bytes(),"/opt/ar/cert":cert.read_bytes(),"/opt/ar/key":key.read_bytes(),"/opt/ids.json":json.dumps([t["task_id"] for t in tasks]).encode(),"/opt/ar/env":f"STUDY_DATA={data}\nSTUDY_CONTROL={control}\nAWS_REGION=us-west-2\n".encode()})
    spec=dict(ImageId=ami,InstanceType="c6i.large",MinCount=1,MaxCount=1,ClientToken=token,MetadataOptions={"HttpTokens":"required"},InstanceInitiatedShutdownBehavior="stop",TagSpecifications=tags("instance",token),UserData=content)
    nic=dict(DeviceIndex=0,SubnetId=subnet["SubnetId"],AssociatePublicIpAddress=True,DeleteOnTermination=True)
    dry(ec2.run_instances,**spec,NetworkInterfaces=[nic])
    # Check teardown authorization before provisioning and log every owned resource.
    sgargs=dict(GroupName="agentroute-"+token,Description="Temporary AgentRoute test1 receiver",VpcId=subnet["VpcId"],TagSpecifications=tags("security-group",token))
    dry(ec2.create_security_group,**sgargs)
    sg=ec2.create_security_group(**sgargs)["GroupId"]
    reg["sg"]=sg;put(ledger,reg)
    instance=None; peer=None; safe_to_terminate=False; measured=False
    try:
        ingress=dict(GroupId=sg,IpPermissions=[dict(IpProtocol="tcp",FromPort=8000,ToPort=8002,IpRanges=[{"CidrIp":srcip+"/32"}])])
        dry(ec2.delete_security_group,GroupId=sg)
        dry(ec2.authorize_security_group_ingress,**ingress)
        dry(ec2.run_instances,**spec,NetworkInterfaces=[dict(nic,Groups=[sg])])
        ec2.authorize_security_group_ingress(**ingress)
        instance=ec2.run_instances(**spec,NetworkInterfaces=[dict(nic,Groups=[sg])])["Instances"][0]["InstanceId"]
        reg["id"]=instance;put(ledger,reg); print("Allocated",instance,flush=True)
        dry(ec2.stop_instances,InstanceIds=[instance]);dry(ec2.terminate_instances,InstanceIds=[instance])
        ec2.get_waiter("instance_running").wait(InstanceIds=[instance])
        row=ec2.describe_instances(InstanceIds=[instance])["Reservations"][0]["Instances"][0]
        host=row["PublicDnsName"]
        if not host.endswith(".us-west-2.compute.amazonaws.com"): raise RuntimeError("Receiver needs an AWS public DNS name covered by its TLS certificate")
        put(vault/"active.json",dict(id=instance,data=data,control=control,host=host,cert=str(cert.relative_to(root))))
        peer=Peer()
        for i in range(90):
            try:
                if peer.command("status")["region"]=="us-west-2": break
            except OSError: pass
            time.sleep(5)
        else: raise RuntimeError("EC2 receiver failed TLS readiness. Check public subnet egress and ingress.")
        measured=True
        env=dict(os.environ,SSL_CERT_FILE=str(cert))
        def stage(name,cmd):
            with (root/"logs"/(name+".log")).open("ab") as log: return subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
        import sys
        rc1=stage("ec2-faults",[sys.executable,"ec2_gpu.py","e4"])
        print("Fault panel exit",rc1,flush=True)
        certpath="/campaign/"+str(cert.relative_to(root))
        transport=root/"runs/transport"
        expected={r["task_id"] for r in checked(root/"study/transport_input.json")["tasks"]}
        prior={k for batch in checked(root/"AWS_TRANSPORT_INVENTORY.json") for k in batch["ids"]}
        accepted={checked(p)["task"] for p in transport.glob("accepted-*.json")}
        if (transport/"complete.json").is_file() and accepted==expected-prior:
            rc2=0
            print("Transport already complete; keeping its recorded measurements.",flush=True)
        else:
            rc2=stage("ec2-transport",["docker","run","--rm","--cap-add=NET_ADMIN","--cpus=1","--memory=2g","-e","SSL_CERT_FILE="+certpath,"-e","PYTHONDONTWRITEBYTECODE=1","-v",str(root)+":/campaign:ro","-v",str(transport)+":/evidence","agentroute-test1-transport:1","python","/campaign/ec2_transport.py","run"])
        reg.update(fault_exit=rc1,transport_exit=rc2);put(ledger,reg)
        if rc1 or rc2: raise RuntimeError(f"Stage exits: E4={rc1}, transport={rc2}. Inspect logs/ec2-*.log; rerun to resume.")
    finally:
        try:
            if measured:
                active=peer.command("status")["capture"]
                if active: peer.command("stop_capture",task=active)
                archive(peer); safe_to_terminate=True
            elif instance: safe_to_terminate=True
        finally:
            if instance:
                if safe_to_terminate:
                    ec2.terminate_instances(InstanceIds=[instance]);ec2.get_waiter("instance_terminated").wait(InstanceIds=[instance])
                else:
                    ec2.stop_instances(InstanceIds=[instance]); print("Capture export incomplete. Retained stopped receiver and disk",instance,flush=True)
            if not instance or safe_to_terminate: ec2.delete_security_group(GroupId=sg)
            reg["teardown"]="terminated" if safe_to_terminate else "inspect";put(ledger,reg)

def snapshot():
    r=root/"runs"
    row={"utc":time.strftime("%Y%m%dT%H%M%SZ",time.gmtime()),"e4_aws_cells":len(list(r.glob("e4-frozen-*/cell-*.json"))),"transport_aws":len(list((r/"transport").glob("accepted-*.json"))),"e5_verified":(r/"e5-frozen/verification.json").exists()}
    put(root/"checkpoints"/(row["utc"]+"-ec2.json"),row);put(root/"checkpoints/LATEST.json",row)
if __name__=="__main__":
    with (root/"runs/network-controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=threading.Event()
        def watch():
            while not stop.wait(1200): snapshot()
        threading.Thread(target=watch,daemon=True).start();snapshot()
        try: run()
        finally: stop.set();snapshot()
