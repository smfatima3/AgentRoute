"""Build the two-experiment, single-region notebook from the frozen study runners."""
import base64, hashlib, io, json, zipfile
from pathlib import Path
src=Path(__file__).resolve().parent
repo=src.parents[1]
out=repo/"outputs/sagemaker_test1"
with zipfile.ZipFile(out/"AgentRoute_CrossRegion_Terminal.zip") as z:
    original={k:z.read(k).decode() for k in z.namelist()}
def between(s,start,end,replacement):
    i=s.index(start);j=s.index(end,i)
    return s[:i]+replacement+s[j:]
files={"east_cli.py":(src/"east_cli.py").read_text(encoding="utf-8-sig"),"ec2_peer_client.py":original["ec2_peer_client.py"]}
files["ec2_receiver.py"]=original["ec2_receiver.py"].replace("us-west-2","us-east-1")
s=original["ec2_transport.py"]
s=between(s,'    prior=[','    generation=', '''    tasks={r["task_id"]:r for r in bundle["tasks"]}
    assert len(tasks)==90
''')
s=s.replace("for rep in range(3):","for rep in [int(os.environ['STUDY_REP'])]:").replace("if tid in prior or receipt.exists(): continue","if receipt.exists(): continue").replace("AWS test1 us-east-1 to EC2 us-west-2","AWS us-east-1 to us-east-1")
s=s.replace('node.save(out/"complete.json",dict(aws=len(list(out.glob("accepted-*.json"))),prior=len(prior)))','node.save(out/f"rep-{rep}-complete.json",dict(rep=rep, expected=30))')
files["ec2_transport.py"]=s
panel=(repo/"work/five_experiments/fault_panel.py").read_text()
panel=panel.replace("measured two-region relay","measured same-region relay").replace("os.getenv('MODAL_REGION')","'us-east-1'").replace("            rate=.5","            if (OUT/f'cell-{ci:02}.json').is_file(): continue\n            rate=.5").replace("(OUT/'server.log').open('w')","(OUT/'server.log').open('a')")
# Allow time for both local checkpoint shards to load before the timed trials.
readiness = '''def wait_for_model(proc):
    started = time.monotonic()
    timeout = 45 * 60
    next_log = started
    while True:
        now = time.monotonic()
        elapsed = now - started
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"vLLM exited with code {code} after {elapsed:.0f}s during startup. See server.log")
        if elapsed >= timeout:
            raise TimeoutError(f"vLLM did not pass /health within {timeout}s. See server.log")
        if now >= next_log:
            print(f"Waiting for vLLM /health ({elapsed:.0f}/{timeout}s). Load progress is in server.log", flush=True)
            next_log = now + 60
        try:
            with urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2):
                pass
        except OSError:
            time.sleep(2)
            continue
        print(f"vLLM ready after {time.monotonic()-started:.0f}s", flush=True)
        return

'''
panel=between(panel, "        deadline=time.monotonic()+600", "        exchange('warmup')", "        wait_for_model(proc)\n")
panel=panel.replace("def main():", readiness+"def main():", 1)
files["fault_panel_east.py"]=panel
files["ec2_gpu.py"]='''import json, os, subprocess, sys, time
from pathlib import Path
from ec2_peer_client import Peer
root=Path(__file__).resolve().parent
base=root.parent
rep=int(sys.argv[1])
peer=Peer()
config=json.loads((root/".aws-study-peer/active.json").read_text())
cert=root/config["cert"]
for mode in ("ordinary","constrained"):
    output=root/"runs"/f"e4-{mode}-{rep}"
    output.mkdir(exist_ok=True)
    if (output/"complete.json").exists(): continue
    shape=peer.command("shape",mode="ordinary" if mode=="ordinary" else "fault")
    attempt=str(time.time_ns())
    (output/f"cohort-{attempt}.json").write_text(json.dumps({"sender":"test1 us-east-1","receiver":peer.ident,"region":"us-east-1","rep":rep,"shape":shape}))
    env=dict(os.environ,DOCKER_HOST="unix://"+str(base/".containers/socket"),RELAY_URL=peer.urls["8001"],RELAY_SECRET=peer.data,LINK_MODE=mode)
    cmd=["docker","run","--rm","--gpus","all","--network","host","--cpus","4","--memory","16g","--shm-size","4g","--user",f"{os.getuid()}:{os.getgid()}"]
    for setting in ("RELAY_URL","RELAY_SECRET","LINK_MODE","USER=agentroute","LOGNAME=agentroute","HOME=/tmp","XDG_CACHE_HOME=/tmp/cache","HF_HUB_OFFLINE=1","PYTHONPATH=/study","VLLM_USE_V1=1","VLLM_HOST_IP=127.0.0.1","PYTHONUNBUFFERED=1","REQUESTS_CA_BUNDLE=/tmp/ec2-peer-ca.pem"):
        cmd+=["-e",setting]
    cmd+=["-v",str(base/"study")+":/study:ro","-v",str(base/"weights")+":/weights:ro","-v",str(output)+":/evidence","-v",str(cert)+":/tmp/ec2-peer-ca.pem:ro","-v",str(root/"fault_panel_east.py")+":/study/fault_panel.py:ro","--entrypoint","python3","vllm/vllm-openai:v0.8.5","/study/fault_panel.py","0",str(rep)]
    with (output/f"attempt-{attempt}.log").open("ab") as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert len(list(output.glob("cell-*.json")))==10 and (output/"complete.json").exists()
'''
s=original["ec2_study.py"].replace("us-west-2","us-east-1").replace("west subnet","east subnet").replace("west region","east region").replace("west-captures","captures").replace("AgentRoute-test1-receiver","AgentRoute-test1-east-peer")
s=s.replace('DNS:*.us-east-1.compute.internal','DNS:*.compute-1.amazonaws.com').replace('host.endswith(".us-east-1.compute.amazonaws.com")','host.endswith((".us-east-1.compute.amazonaws.com",".compute-1.amazonaws.com"))')
s=s.replace('def run():','def run(rep):').replace('reg={"attempt":token,"region":"us-east-1"}','reg={"attempt":token,"region":"us-east-1","rep":rep,"subnet":subnet["SubnetId"],"receiver_az":subnet["AvailabilityZone"]}')
s=s.replace('env=dict(os.environ,SSL_CERT_FILE=str(cert))','env=dict(os.environ,SSL_CERT_FILE=str(cert),STUDY_REP=str(rep))')
s=s.replace('[sys.executable,"ec2_gpu.py","e4"]','[sys.executable,"ec2_gpu.py",str(rep)]')
s=between(s,'        expected={r["task_id"]','            rc2=0','''        expected={r["task_id"] for r in tasks if r["repetition"]==rep}
        accepted={checked(p)["task"] for p in transport.glob("accepted-*.json")}
        if expected<=accepted:
''')
s=s.replace('"-e","PYTHONDONTWRITEBYTECODE=1"','"-e","STUDY_REP","-e","PYTHONDONTWRITEBYTECODE=1"')
s=s.replace('r.glob("e4-frozen-*/cell-*.json")','r.glob("e4-*/cell-*.json")').replace(',"e5_verified":(r/"e5-frozen/verification.json").exists()','')
s=s.replace('with (root/"runs/network-controller.lock")','with (root.parent/"runs/network-controller.lock")')
s=s.replace('        try: run()','''        try:
            planned=checked(root/"study/transport_input.json")["tasks"]
            for rep in range(3):
                done={checked(p)["task"] for p in (root/"runs/transport").glob("accepted-*.json")}
                expected={r["task_id"] for r in planned if r["repetition"]==rep}
                if expected<=done and all((root/"runs"/f"e4-{mode}-{rep}"/"complete.json").is_file() for mode in ("ordinary","constrained")):continue
                run(rep)''')
assert "AWS_TRANSPORT_INVENTORY" not in s and "try: run()" not in s and "def run(rep)" in s
network_cmd='["docker","run","--rm","--cap-add=NET_ADMIN"'
assert s.count(network_cmd)==1
files["ec2_study.py"]=s.replace(network_cmd,'["docker","--host","unix:///var/run/docker.sock","run","--rm","--network","agentroute-transport-east","--cap-add=NET_ADMIN"')
policy=original["AgentRouteCrossRegionPolicy.json"].replace("us-west-2","us-east-1").replace("AgentRoute-test1-receiver","AgentRoute-test1-east-peer").replace("Oregon","Virginia").replace("WestVpc","EastVpc")
files["AgentRouteEastRegionPolicy.json"]=policy
(out/"AgentRouteEastRegionPolicy.json").write_text(policy,encoding="utf-8")
files["run-east.sh"]='''#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/SageMaker/AgentRoute_2026_11_25/same_region_e4_transport"
action="${1:-status}"
case "$action" in check|start|status|verify) ;; *) echo "Use check, start, status or verify" >&2; exit 2;; esac
py="${AR_PYTHON:-python3}"
if ! "$py" -c 'import boto3' 2>/dev/null; then py="$HOME/anaconda3/envs/JupyterSystemEnv/bin/python"; fi
exec "$py" -u east_cli.py "$action"
'''
files["recover-study-images.sh"]=(src/"recover-study-docker.sh").read_text()
bundle=io.BytesIO()
with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
    for name,body in sorted(files.items()):
        if name.endswith(".py"):compile(body,name,"exec")
        z.writestr(name,body.encode())
blob=bundle.getvalue()
nbname="AgentRoute_E4_Physical_Transport_US_East.ipynb"
nb=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"},"agentroute_east":{"sha256":hashlib.sha256(blob).hexdigest(),"files":base64.b64encode(blob).decode()}},cells=[])
def cell(kind,s):
    c=dict(id=f"east-{len(nb['cells']):02}",cell_type=kind,metadata={},source=s.strip().splitlines(keepends=True))
    if kind=="code": c.update(outputs=[],execution_count=None)
    nb["cells"].append(c)
md=lambda s:cell("markdown",s)
code=lambda s:cell("code",s)
md("""# AgentRoute · E4 and physical transport in Northern Virginia
Run from the existing SageMaker **test1** study directory. Both ends use **us-east-1**. E4 uses the L40S on test1 and sends real peer reports to a separate EC2 CPU host. Physical transport replays messages over that link, shapes both ends for constrained runs, and records packet captures at the receiver.

This is a fresh same-region cohort: **60 E4 cells** (2 policies × 5 conditions × 2 link modes × 3 repetitions) and **90 transport cases** (18 baseline anchors + 72 scaling cases). Historical results stay in the original study folder. The new work lives in `same_region_e4_transport/`. One receiver is provisioned per repetition, and E4 and transport share it sequentially. The receiver AZ is recorded; the design requires distinct hosts within one region.

**Execution.** Keep this notebook’s filename. Run Setup, Check, then Start in order. Run All performs the same sequence. An active controller on test1 holds the shared lock; Start will report it and return. Rerun Start once the lock is free. Keep the SageMaker instance running. The notebook does not stop the existing job.

**Budget time for the full design.** The transport measurement windows total approximately 11.9 hours, plus E4, calibration, startup and export. Each repetition uses its own temporary c6i.large receiver; EC2, EBS, IPv4 and applicable network charges accrue.""")
md("## Setup\nThe cell installs the included same-region runners and copies the frozen transport plan and replay code. It reuses the model and fault-test dependencies already on test1.")
code('''from pathlib import Path
import base64, fcntl, hashlib, io, json, os, shutil, zipfile
base=Path.home()/"SageMaker"/"AgentRoute_2026_11_25"
folder=base/"same_region_e4_transport"
folder.mkdir(exist_ok=True)
os.chdir(folder)
m=json.loads((base/"AgentRoute_E4_Physical_Transport_US_East.ipynb").read_text())["metadata"]["agentroute_east"]
raw=base64.b64decode(m["files"],validate=True)
assert hashlib.sha256(raw).hexdigest()==m["sha256"]
for name in ("runs/transport","checkpoints","logs","study"):
    (folder/name).mkdir(parents=True,exist_ok=True)
trusted_previous={
    "fault_panel_east.py":"6704f2e1ce82a84a4785170cbc2047490cd5b4f38317a2d605a6b33716a751c1",
    "east_cli.py":"80dbfb0ade2401deafcbcae3b4d0ae28dd9f91638dbc97a911542dc5da534d71",
    "ec2_study.py":"6a2f24816105e396ca29e9947c411b0916945d696defec27848abd9622e8f7ac",
    "recover-study-images.sh":"79a1cd2af88197fc917889acb4326874644ccfcce29995c49d423ab25372792a",
}
with (folder/"install.lock").open("a") as install, (base/"runs/network-controller.lock").open("a") as run_lock:
    fcntl.flock(install,fcntl.LOCK_EX)
    try: fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError("A study controller is active. Rerun Setup after it exits.")
    def install_file(path,data):
        if path.exists():
            if path.read_bytes()==data:return
            if hashlib.sha256(path.read_bytes()).hexdigest()!=trusted_previous.get(path.name):
                raise RuntimeError("Existing same-region file differs; inspect before replacing: "+str(path))
        tmp=path.with_suffix(".install")
        tmp.write_bytes(data);tmp.replace(path)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for name in archive.namelist():
            assert Path(name).name==name
            install_file(folder/name,archive.read(name))
    for name in ("physical_node.py","transport_input.json"):
        install_file(folder/"study"/name,(base/"study"/name).read_bytes())
print("Ready in", folder)''')
md("""## Check access and dependencies
The preflight uses the SageMaker execution role. Its east-region permissions must cover EC2 reads, tagged instance launch, security-group creation and cleanup. If AWS denies access, give the generated `same_region_e4_transport/AgentRouteEastRegionPolicy.json` to the account administrator for review and attachment to `AmazonSageMaker-ExecutionRole-20260123T101297`. The notebook uses a default public subnet with an internet gateway and restricts receiver ingress to the notebook’s egress IP. It also tests the GPU image and corrected read-only TLS certificate mount before allocation.""")
def bash(op):code('%%bash\nset -euo pipefail\ncd "$HOME/SageMaker/AgentRoute_2026_11_25/same_region_e4_transport"\nbash run-east.sh '+op)
md("""### Restore the study Docker daemon
This cell reconnects to the persisted image store. If the study daemon is down, it starts it using the existing configuration. It checks the frozen image ID, CUDA access and the transport image. An active network controller holds the shared lock; wait for it to exit before running recovery. The receiver is provisioned later by Start.""")
code('%%bash\nset -euo pipefail\ncd "$HOME/SageMaker/AgentRoute_2026_11_25/same_region_e4_transport"\nbash recover-study-images.sh')
bash("check")
md("## Start or resume\nRuns detached and prints the controller log path. A completed cell or accepted case is skipped on retry. Each case retains its journal and the controller checkpoints counts every 20 minutes. E4 allows up to 45 minutes for vLLM startup before warmup and timed measurements. During startup, the current E4 attempt log reports the health check each minute and the matching `server.log` records shard loading.")
bash("start")
md("## Progress\nRerun to inspect accepted cases, completed fault cells and the latest journal. At the lowest offered load a case can take roughly 67 minutes before its receipt appears.")
bash("status")
md("""## Verify after completion
In the **test1 terminal** after Setup, the same Bash commands are available without the Jupyter `%%bash` line:

```bash
cd "$HOME/SageMaker/AgentRoute_2026_11_25/same_region_e4_transport"
bash run-east.sh check
bash run-east.sh start
bash run-east.sh status
# After all three repetitions have finished
bash run-east.sh verify
```

Verification checks the E4 scenario identities and event counts, transport calibration and request accounting, and receiver-side capture hashes. A failed capture export retains the stopped receiver and disk for recovery. See `logs/controller-*.log`, `logs/ec2-faults.log` and `logs/ec2-transport.log` for failures. Physical transport measures message delivery; E4 additionally measures live model behavior. Report all same-region outcomes separately from historical observations.""")
(out/nbname).write_text(json.dumps(nb,indent=1),encoding="utf8")
print(out/nbname,len(files),"embedded files")
