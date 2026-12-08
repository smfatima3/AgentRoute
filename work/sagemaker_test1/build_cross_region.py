"""Build the cross-region operational notebook and its matching terminal bundle."""
import base64,hashlib,io,json,os,subprocess,sys,zipfile
from pathlib import Path
import runpy
here=Path(__file__).resolve().parent
module=runpy.run_path(str(here/"build_ec2_notebook.py"))
dst=module["dst"]
files=module["files"].copy()
files["cross_region_cli.py"]=(here/"cross_region_cli.py").read_text(encoding="utf-8-sig")
# Cross-region logs retain the AWS error code without the long encoded token.
files["ec2_study.py"]=files["ec2_study.py"].replace("        try: run()\n        finally:",'''        try: run()
        except ClientError as exc:
            err=exc.response["Error"]
            print(err["Code"],err["Message"].split("Encoded authorization failure message")[0],flush=True)
            raise SystemExit(1)
        finally:''')
role="AmazonSageMaker-ExecutionRole-20260123T101297"
arn="arn:aws:ec2:us-west-2:221556121229:"
name="AgentRoute-test1-receiver"
policy=json.loads((dst/"AgentRouteReceiverLaunch.json").read_text())
def stmt(sid,actions,resources,condition):
    policy["Statement"].append(dict(Sid=sid,Effect="Allow",Action=actions,Resource=resources,Condition=condition))
region={"StringEquals":{"aws:RequestedRegion":"us-west-2"}}
request={"StringEquals":{"aws:RequestTag/Name":name},"Null":{"aws:RequestTag/AgentRouteAttempt":"false"}}
owned={"StringEquals":{"ec2:ResourceTag/Name":name},"Null":{"ec2:ResourceTag/AgentRouteAttempt":"false"}}
stmt("InspectReceiverResources",["ec2:DescribeInstances","ec2:DescribeSubnets","ec2:DescribeRouteTables","ec2:DescribeImages","ec2:DescribeSecurityGroups"],"*",region)
stmt("CreateReceiverGroup","ec2:CreateSecurityGroup",arn+"security-group/*",request)
stmt("UseWestVpcForReceiverGroup","ec2:CreateSecurityGroup",arn+"vpc/*",region)
stmt("TagReceiverGroupAtCreation","ec2:CreateTags",arn+"security-group/*",{"StringEquals":{"ec2:CreateAction":"CreateSecurityGroup","aws:RequestTag/Name":name},"ForAllValues:StringEquals":{"aws:TagKeys":["Name","AgentRouteAttempt"]}})
stmt("ManageTaggedReceiverGroup",["ec2:AuthorizeSecurityGroupIngress","ec2:DeleteSecurityGroup"],arn+"security-group/*",owned)
stmt("ReleaseTaggedReceiver",["ec2:StopInstances","ec2:TerminateInstances"],arn+"instance/*",owned)
files["AgentRouteCrossRegionPolicy.json"]=json.dumps(policy,indent=2)+"\n"
shell='''#!/usr/bin/env bash
set -euo pipefail
cd "${HOME}/SageMaker/AgentRoute_2026_11_25"
action="${1:-status}"
case "$action" in
  check|start|status|verify) ;;
  *) echo "Usage: bash agentroute-cross-region.sh {check|start|status|verify}" >&2; exit 2 ;;
esac
py="${AR_PYTHON:-python3}"
if ! "$py" -c 'import boto3' 2>/dev/null; then
  py="$HOME/anaconda3/envs/JupyterSystemEnv/bin/python"
fi
"$py" -c 'import boto3' || { echo "Point AR_PYTHON to a Python with boto3." >&2; exit 1; }
exec "$py" -u cross_region_cli.py "$action"
'''
files["agentroute-cross-region.sh"]=shell
for n,s in files.items():
    if n.endswith(".py"):compile(s,n,"exec")
for name in ("AgentRouteCrossRegionPolicy.json",):
    (dst/name).write_bytes(files[name].encode())
bundle=io.BytesIO()
with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
    for n,s in sorted(files.items()):z.writestr(n,s.encode())
zipname="AgentRoute_CrossRegion_Terminal.zip"
(dst/zipname).write_bytes(bundle.getvalue())
digest=hashlib.sha256(bundle.getvalue()).hexdigest()
nbname="AgentRoute_CrossRegion.ipynb"
nb={"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"},"agentroute":{"payload":base64.b64encode(bundle.getvalue()).decode(),"sha256":digest}},"cells":[]}
def cell(kind,s):
    c=dict(id="ar-%02d"%len(nb["cells"]),cell_type=kind,metadata={},source=s.strip().splitlines(keepends=True))
    if kind=="code":c.update(outputs=[],execution_count=None)
    nb["cells"].append(c)
md=lambda s:cell("markdown",s)
code=lambda s:cell("code",s)
md("""# AgentRoute cross-region run on SageMaker
Run this notebook from the existing **test1** workspace. East runs the L40S model and sends traffic. A temporary **c6i.large in us-west-2** receives traffic and records packet captures. EC2, EBS, public IPv4 and data transfer can incur charges.

| Work | Verified at handoff | Scheduled here |
|---|---:|---:|
| E1/E2 live systems panel | 270/270 | Recheck saved statistics |
| E3 quality | 1,008/1,008 | Independently recheck scores |
| E4 faults | 4/60 | Resume 56 cells |
| Physical transport | 48/90 | Resume 42 cases |
| E5 reproduction | 12/12 answers matched | Read the final verification receipt |

Prior and AWS rows use different providers. Report the cohorts separately. Calibration measures the added latency and bandwidth on each new transport attempt. Passing calibration alone does not establish a communication bottleneck.

**Run order.** Keep the filename `AgentRoute_CrossRegion.ipynb`. Upload it to `~/SageMaker/AgentRoute_2026_11_25` and select a Python kernel. Run the setup cell, then **Check**. Run **Start** when Check passes. **Run All** also launches the pending work after a successful check. Closing the Jupyter tab leaves the detached controller running while test1 stays in service.""")
md("## Install the runner files\nThe notebook contains its own terminal bundle and verifies its SHA-256 before installing. It uses the model, raw evidence and frozen images already on test1.")
code('''from pathlib import Path
import base64, fcntl, hashlib, io, json, os, zipfile
root=Path.home()/"SageMaker"/"AgentRoute_2026_11_25"
os.chdir(root)
metadata=json.loads((root/"AgentRoute_CrossRegion.ipynb").read_text())["metadata"]["agentroute"]
payload=base64.b64decode(metadata["payload"],validate=True)
assert hashlib.sha256(payload).hexdigest()==metadata["sha256"]
with (root/"runs/network-controller.lock").open("a") as guard:
    try: fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("Controller active. Existing runners are in use.")
    else:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in archive.namelist():
                assert name==Path(name).name
                path=root/name
                data=archive.read(name)
                if not path.exists() or path.read_bytes()!=data:
                    tmp=path.with_suffix(".install")
                    tmp.write_bytes(data)
                    tmp.replace(path)
        print("Installed the cross-region runner in",root)
''')
md("""## Fix the known IAM denial
The last run stopped at the west-region `ec2:RunInstances` dry run. The principal was the **SageMaker execution role** `AmazonSageMaker-ExecutionRole-20260123T101297`. A policy created in IAM takes effect for this notebook when attached to that role. The bundle includes `AgentRouteCrossRegionPolicy.json` for an AWS administrator to review. It covers regional reads, tagged receiver launches, creation-time tags, security-group ingress and teardown.

**Administrator shell only.** Use these commands from a directory containing the supplied JSON, with the administrator’s AWS login. The inline policy name below is specific to this study. The put command creates or updates that named inline policy. Keep IAM administration outside the experiment role.

```bash
ROLE=AmazonSageMaker-ExecutionRole-20260123T101297
aws sts get-caller-identity
aws iam list-attached-role-policies --role-name "$ROLE"
aws iam list-role-policies --role-name "$ROLE"
aws iam put-role-policy --role-name "$ROLE" --policy-name AgentRouteCrossRegionReceiver --policy-document file://AgentRouteCrossRegionPolicy.json
aws iam get-role-policy --role-name "$ROLE" --policy-name AgentRouteCrossRegionReceiver --query PolicyName --output text
```

Permission boundaries, organization policies, restricted AMIs, quotas or disabled public networking can still prevent launch. After an IAM change, rerun **Check**. A successful AWS DryRun returns the expected `DryRunOperation` code, which the runner treats as success. Ingress and cleanup authorization for the exact new IDs are checked during provisioning. [AWS EC2 permissions](https://docs.aws.amazon.com/service-authorization/latest/reference/list_ec2.html) · [Tagging at creation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/iam-policies-for-tagging.html)""")
md("""## Check
These executable notebook cells use `%%bash` on the first line. Jupyter starts each Bash cell in a fresh shell, so each cell changes to the study directory. In a JupyterLab **Terminal**, omit the `%%bash` line. The check confirms the notebook ARN and account, the west subnet’s internet route, launch permission, GPU, image digest, model files, evidence and the transport container’s ability to apply network shaping.""")
bash=lambda cmd:code('%%bash\nset -euo pipefail\ncd "$HOME/SageMaker/AgentRoute_2026_11_25"\n'+cmd)
bash('bash agentroute-cross-region.sh check')
md("""## Start or resume
The sender admits one network controller. E4 and physical transport use the same link sequentially. The controller writes progress to EBS every 20 minutes and saves completed measurements as they finish. The receiver permits TLS traffic on ports 8000–8002 from test1’s public egress IPv4 address. Both hosts need outbound network access. The receiver requests a guest shutdown after 12 hours.""")
bash('bash agentroute-cross-region.sh start')
md("## Check status\nRerun this cell any time. The final E5 verification is authoritative if an older checkpoint gives a different count.")
bash('bash agentroute-cross-region.sh status')
md("""## Run from a JupyterLab Terminal instead
If you already ran the notebook setup cell, start at `bash agentroute-cross-region.sh check`. For a terminal-only run, upload the matching `AgentRoute_CrossRegion_Terminal.zip` into the study folder first. Both entry points use the same lock, code and receipts.

```bash
set -euo pipefail
cd "$HOME/SageMaker/AgentRoute_2026_11_25"
printf '%s  %s\\n' 'DIGEST' 'AgentRoute_CrossRegion_Terminal.zip' | sha256sum --check
flock -n runs/network-controller.lock unzip -oq AgentRoute_CrossRegion_Terminal.zip
bash agentroute-cross-region.sh check
bash agentroute-cross-region.sh start
bash agentroute-cross-region.sh status
```

The start command prints the PID and exact log path. To follow progress, use `tail -f` on that path. Ctrl+C exits the log viewer while the controller continues.
""".replace('DIGEST',digest))
md("""## Diagnose a stopped run and verify completion
Use the following in the **test1 Terminal**. A checkpoint is a progress snapshot. A completed measurement has a saved cell or a validated transport receipt. `verify` rereads those receipts, checks AWS capture hashes and requires both panel completion markers. Run it after the controller exits.

```bash
cd "$HOME/SageMaker/AgentRoute_2026_11_25"
aws sts get-caller-identity --query Arn --output text
aws ec2 describe-instances --region us-west-2 --filters 'Name=tag:Name,Values=AgentRoute-test1-receiver' --query 'Reservations[].Instances[].[InstanceId,State.Name,Placement.AvailabilityZone]' --output table
ls -lt logs/cross-region-*.log
tail -n 25 logs/ec2-faults.log logs/ec2-transport.log
cat checkpoints/LATEST.json
bash agentroute-cross-region.sh verify
```

| Observation | What to check |
|---|---|
| UnauthorizedOperation during Check | Read the action, resource and role shown in the error. Confirm the role has the policy above in the indicated account. |
| No default west subnet with an internet route | Ask the VPC administrator for a suitable public west subnet. This runner selects a default-for-AZ subnet with an active internet gateway route. |
| GPU Docker socket or digest check fails | Check `nvidia-smi` and the study daemon at `.containers/socket`. The frozen GPU image and CPU transport image live in different Docker daemons. |
| Controller exits before a cell closes | Inspect its timestamped log, then the stage log. Check the west instance state before resuming. |
| Link fails the frozen tolerances | Inspect `runs/transport/attempt-*/validation.json`. Required added RTT is 35–65 ms and constrained throughput is 8.5–11.5 Mbit/s. Retain that attempt. |
| Export fails or the notebook stops unexpectedly | Inspect `.aws-study-peer/<attempt>/resource.json` for the receiver ID. Preserve its EBS disk until the captures are recovered. Check for residual instances and security groups before retrying. |

**Result locations.** E4 cells and errors are under `runs/e4-frozen-*`. Transport metrics, partial attempts and accepted receipts are under `runs/transport`. Receiver-side captures and checksum inventories are under `runs/west-captures`. Runtime credentials are in the restricted `.aws-study-peer` directory. Exclude this directory from publications. A clean run terminates its own receiver and removes its security group. The SageMaker notebook remains in service.""")
(dst/nbname).write_text(json.dumps(nb,indent=1),encoding="utf8")
print(nbname,len(nb["cells"]),"cells;",zipname,len(bundle.getvalue()),"bytes")
