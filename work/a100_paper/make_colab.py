"""Produce a single-upload notebook from the verified portable A100 package."""
import base64
import hashlib
import io
import json
import lzma
import tarfile
import zipfile
from pathlib import Path
from make_notebook import notebook

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs/agentroute_a100"
BUNDLE=OUT/"AgentRoute_A100"
TARGET=OUT/"AgentRoute_A100_Colab.ipynb"

def replace_once(src,old,new):
    if src.count(old)!=1:raise ValueError("Expected one occurrence of "+old[:100])
    return src.replace(old,new)

def make_cells():
    cells=[]
    def add(kind,key,body):
        cell={"id":key,"cell_type":kind,"metadata":{"id":key},"source":body.strip().splitlines(keepends=True)}
        if kind=="code":cell.update(execution_count=None,outputs=[])
        if key in ("bootstrap-code","embedded-data"):cell["metadata"].update(cellView="form",jupyter={"source_hidden":True})
        cells.append(cell)
    def md(k,body):add("markdown",k,body)
    def code(k,body):add("code",k,body)
    md("intro","""# AgentRoute · A100 experiments on Google Colab

Upload this notebook through **File → Upload notebook**, choose **Runtime → Change runtime type → A100 GPU**, and run the cells in order. On first use, approve the Google Drive mount. The notebook carries its runner, benchmark inputs, baseline source and historical summaries. Public model weights and Python dependencies download at runtime.

By default Colab can run private quality (E3), independent repeats (E5), and held-out MMLU/BBH for Qwen3-8B and Qwen3-14B. Live scaling (E1/E2), E4 and physical transport additionally require an SSH-accessible Linux CPU receiver. Once configured, the notebook runs 90 fresh transport cases, E4 on all three models including 1.7B, and E1/E2 on both larger models. Keep network results as a separate Colab-to-peer cohort.

The saved unit is a case, cell, question or repeat. Use a single Colab runtime for a given study folder. On a replacement runtime, reopen this notebook and use the same folder. Run all cells to continue, or run the first three code cells and the **last** cell to export partial results without installing GPU packages.""")
    setup=(HERE/"colab_bootstrap.py").read_text()
    code("bootstrap-code","#@title Embedded package installer\n"+setup)
    code("embedded-data",'''#@title Restore the embedded experiment files
ROOT=Path("/content/agentroute_a100_colab")
PAYLOAD="__STUDY_PAYLOAD__"
FROZEN_HASH="__STUDY_DIGEST__"
installed=install_payload(PAYLOAD,FROZEN_HASH,ROOT)
print(f"Restored and checked {len(installed)} study files.")''')
    md("configure-help","""## Connect Google Drive and select panels
Start with the defaults if only the A100 is available. To enable the network panels, enter a receiver SSH destination (e.g. user@hostname), its reachable IPv4, and its region or data-center label. Add two Colab Secrets named **AGENTROUTE_SSH_KEY** and **AGENTROUTE_KNOWN_HOSTS**. The first contains your private SSH key and the second contains the receiver's verified OpenSSH known-hosts line. Grant this notebook access to those two secrets. Credentials are written only under the temporary Colab runtime.

The CPU host needs Docker, OpenSSL, bash, tar, iproute2, netem and passwordless permission to run the study's traffic-control commands on its dedicated Docker veth. Allow SSH and sender access to TCP 18443 on the receiver. The notebook builds the receiver image and verifies a TLS echo and traffic shaping. If Colab's region is unknown, retain the default sender label and report the observed path without a same-region claim.""")
    code("configure",'''#@title Persistent storage and experiment selection
from google.colab import drive
from IPython.display import display
import os, sys, shutil, subprocess, time, fcntl, re
drive.mount("/content/drive")
STUDY_FOLDER="AgentRoute_A100_Colab" #@param {type:"string"}
if not re.fullmatch(r"[A-Za-z0-9_.-]+",STUDY_FOLDER) or STUDY_FOLDER in (".",".."):
    raise ValueError("Choose one study folder name")
DRIVE=Path("/content/drive/MyDrive")/STUDY_FOLDER
RESULTS=DRIVE/"results"
EXPORTS=DRIVE/"exports"
DRIVE.mkdir(parents=True,exist_ok=True)
RESULTS.mkdir(exist_ok=True)
EXPORTS.mkdir(exist_ok=True)
PEER_SSH="" #@param {type:"string"}
PEER_IPV4="" #@param {type:"string"}
PEER_LOCATION="" #@param {type:"string"}
SENDER_LOCATION="Google Colab (region undisclosed)" #@param {type:"string"}
# Edit either list to run a subset per session. All planned panels remain in the coverage report.
MODELS=["1.7B","8B","14B"]
STAGES=["e3","e5","e4","transport","live","heldout"]
peer_fields=[PEER_SSH.strip(),PEER_IPV4.strip(),PEER_LOCATION.strip()]
if any(peer_fields) and not all(peer_fields):raise ValueError("Supply all three receiver settings or clear all three.")
if not all(peer_fields):STAGES=[s for s in STAGES if s not in ("e4","transport","live")]
env=os.environ.copy()
env.update(AGENTROUTE_RESULTS=str(RESULTS),AGENTROUTE_EXPORTS=str(EXPORTS),AGENTROUTE_BACKUP="",
           AGENTROUTE_PEER_SSH=PEER_SSH,AGENTROUTE_PEER_IP=PEER_IPV4,AGENTROUTE_PEERS="[]",
           AGENTROUTE_PEER_LOCATION=PEER_LOCATION,AGENTROUTE_SENDER_LOCATION=SENDER_LOCATION,
           CUDA_VISIBLE_DEVICES="0",VLLM_USE_V1="1",VLLM_HOST_IP="127.0.0.1",PYTHONUNBUFFERED="1",
           PYTHONDONTWRITEBYTECODE="1",HF_HOME="/content/agentroute_hf")
runner=str(ROOT/"runner/campaign.py")
gpu_python=ROOT/".envs/gpu/bin/python"
lockpath=ROOT/"controller.lock"
def active():
    with lockpath.open("a") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False
print("Enabled stages:", STAGES, "  Models:", MODELS, "\\nDurable results:", RESULTS)
if not PEER_SSH:print("Physical transport, E4 and live E1/E2 await a separate CPU receiver.")
print("Export-only recovery: jump to the last cell now.")''')
    md("install-help","""## Install the GPU and baseline environments
This cell checks the assigned GPU first. It sets up Python 3.12 environments on Colab's temporary disk. A fresh runtime reinstalls dependencies. Results and checkpoints stay in Drive.""")
    original=next("".join(c["source"]) for c in notebook()["cells"] if c["cell_type"]=="code" and "python312 =" in "".join(c["source"]))
    code("install",'''available=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True,capture_output=True) if shutil.which("nvidia-smi") else None
if available is None or available.returncode or "A100" not in available.stdout:
    raise RuntimeError("Select an A100 in Runtime > Change runtime type. You can still use the final export cell without a GPU.")
print(available.stdout.strip())
'''+original)
    md("run-help","""## Run or resume
The controller writes raw attempts, accepted receipts and logs directly to Drive, with a progress checkpoint every 20 minutes. Colab can reclaim a VM before the full matrix finishes. Resume with the same notebook, Drive folder, A100 class and runtime settings. Completed units pass an integrity check before reuse. Run only one session against a given results folder.""")
    original=next("".join(c["source"]) for c in notebook()["cells"] if c["cell_type"]=="code" and "controller-{time.time_ns()}" in "".join(c["source"]))
    launch=original[original.index("if not STAGES:"):]
    code("launch",'''if PEER_SSH and any(s in STAGES for s in ("e4","transport","live")):
    from google.colab import userdata
    vault=ROOT/".ssh-runtime"
    vault.mkdir(mode=0o700,exist_ok=True)
    for secret,filename,var in (("AGENTROUTE_SSH_KEY","key","AGENTROUTE_SSH_KEY_FILE"),("AGENTROUTE_KNOWN_HOSTS","known_hosts","AGENTROUTE_KNOWN_HOSTS_FILE")):
        p=vault/filename
        fd=os.open(p,os.O_CREAT|os.O_WRONLY|os.O_TRUNC,0o600)
        with os.fdopen(fd,"w") as f:f.write(userdata.get(secret).strip()+"\\n")
        env[var]=str(p)
'''+launch)
    md("status-help","""## Progress
Rerun this cell to see accepted versus planned units. The most recent controller log and checkpoint timestamp help distinguish slow cases from a stopped session.""")
    code("progress",'''subprocess.run([sys.executable,runner,"status"],env=env,check=True)
p=RESULTS/"checkpoints/LATEST.json"
if p.exists():print("Latest checkpoint:",json.loads(p.read_text())["utc"])
print("Controller active in this runtime:",active())
logs=sorted((RESULTS/"logs").glob("controller-*.log"))
if logs:
    with logs[-1].open("rb") as f:
        f.seek(0,2);f.seek(max(0,f.tell()-1600));print(f.read().decode(errors="replace"))''')
    md("export-help","""## Save the results ZIP to Google Drive
The final cell waits for the local writer, validates receipts, calculates statistics, verifies every file in the ZIP and writes its SHA-256 sidecar. Open **My Drive → your study folder → exports** to retrieve it. If a previous runtime ended, you can export its saved evidence from a CPU runtime. An interrupted or incomplete study is labelled accordingly. Every new result and available raw capture is included. The notebook carries selected historical evidence and a full historical file-hash inventory; the older bulk journals and packet captures remain in the original full package.""")
    code("export",'''while active():time.sleep(30)
job=subprocess.run([sys.executable,runner,"export"],cwd=ROOT,env=env,text=True,capture_output=True)
if job.returncode:raise RuntimeError((job.stderr or job.stdout)[-4000:])
package=Path(job.stdout.strip().splitlines()[-1])
assert package.parent==EXPORTS and package.is_file() and package.with_suffix(".zip.sha256").is_file()
print((RESULTS/"report/RESULTS.md").read_text())
print("\\nVerified ZIP in Google Drive:",package)
print("SHA-256:",package.with_suffix(".zip.sha256").read_text().split()[0])
DOWNLOAD_TO_BROWSER=False #@param {type:"boolean"}
if DOWNLOAD_TO_BROWSER:
    from google.colab import files
    files.download(str(package))''')
    return dict(nbformat=4,nbformat_minor=5,metadata={"colab":{"name":TARGET.name,"provenance":[]},"accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},cells=cells)

def historical():
    archive=BUNDLE/"prior_evidence.zip"
    pack=io.BytesIO()
    with zipfile.ZipFile(archive) as src,zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as dst:
        hashes=json.loads(src.read("SHA256.json"))
        for n,h in hashes.items():
            if ("/metrics.json" in n and n.startswith("modal/") or n.startswith(("heldout/statistics/","modal/agentroute-e4-","modal/agentroute-e5-")) or n in ("experiment3/experiment3.tar.gz","live_results/cells.json","E12_LIVE_PAIRED.json","E5_PRIVATE_VERIFICATION.json","E5_INDEPENDENT_SCORE_AUDIT.json","AWS_TRANSPORT_INVENTORY.json")):
                if n.endswith((".png",".pdf",".prom",".txt")):continue
                b=src.read(n)
                if hashlib.sha256(b).hexdigest()!=h:raise ValueError(n)
                dst.writestr(n,b)
        dst.writestr("FULL_HISTORICAL_SHA256.json",json.dumps(hashes,sort_keys=True))
    return pack.getvalue()

def files_to_embed(nb):
    manifest=json.loads((BUNDLE/"PACKAGE_SHA256.json").read_bytes())
    omit={"prior_evidence.zip","inputs/notebook_source.ipynb","inputs/upstream-objects.zip","README.md"}
    files={n:(BUNDLE/n).read_bytes() for n in manifest if n not in omit}
    for n,b in files.items():
        assert hashlib.sha256(b).hexdigest()==manifest[n],n
    def adapt(name,old,new):
        files[name]=replace_once(files[name].decode(),old,new).encode()
    # Omit the upstream demonstration media, but keep commit names, trees, code, and data.
    skip={"agentnet":{"421aaf527daecaa8042f9f87c02fa2abee7bf1f6","36b06cd666c83693c4b28eac352111094cf70a5e","7fecc5dd5427edb460b6b5b4831a69afc2ea0165"},
          "safesieve":{"fd99e883f917599131e9da655bf59abd7c60d5e3"}}
    pack=io.BytesIO()
    with zipfile.ZipFile(BUNDLE/"inputs/upstream-objects.zip") as src,zipfile.ZipFile(pack,"w",zipfile.ZIP_STORED) as z:
        for n in src.namelist():
            parts=n.split("/")
            if parts[1]=="objects" and "".join(parts[2:]) in skip.get(parts[0],()):continue
            z.writestr(zipfile.ZipInfo(n),src.read(n))
    files["inputs/upstream-objects.zip"]=pack.getvalue()
    files["inputs/historical_subset.zip"]=historical()
    adapt("runner/heldout.py",'dest=OUT/"dependencies"/"upstream"','dest=ROOT/".upstream"')
    adapt("runner/heldout.py",'    if not (repo/".git"/"index").exists():','''    if not (repo/".git"/"agentroute-ready").is_file():''')
    adapt("runner/heldout.py",'        subprocess.run(["git","-C",str(repo),"checkout","--detach",head],check=True)','''        omissions={"agentnet":["Video/Recording 2025-04-22 235246 (online-video-cutter.com).mp4","Video/Recording_Agentnet.gif","AgentNet.pdf"],"safesieve":["pipeline.jpg"]}
        git=["git","-C",str(repo)]
        subprocess.run(git+["read-tree",head],check=True)
        if name in omissions:
            subprocess.run(git+["update-index","--skip-worktree","--",*omissions[name]],check=True)
        subprocess.run(git+["checkout-index","--all","--force"],check=True)
        subprocess.run(git+["update-ref","--no-deref","HEAD",head],check=True)
        verify_upstream(name,dest)
        (repo/".git/agentroute-ready").write_text(head)''')
    adapt("runner/campaign.py",'(OUT/"controller.lock")','(ROOT/"controller.lock")')
    adapt("runner/network.py",'        self.location=params.get', '''        key=os.environ.get("AGENTROUTE_SSH_KEY_FILE")
        known=os.environ.get("AGENTROUTE_KNOWN_HOSTS_FILE")
        if key and known:self.ssh[-1:-1]=["-i",key,"-o","IdentitiesOnly=yes","-o","UserKnownHostsFile="+known]
        self.location=params.get''')
    adapt("runner/report.py","dest=ROOT/(","dest=Path(os.environ.get('AGENTROUTE_EXPORTS',ROOT))/(")
    adapt("runner/report.py",'members["AgentRoute_A100.ipynb"]','members["AgentRoute_A100_Colab.ipynb"]')
    adapt("runner/report.py",'    manifest={}\n    part=', '''    historical_full=OUT.parent/"prior_evidence.zip"
    if historical_full.is_file():
        if sha(historical_full)!=read(DATA/"prior_archive_identity.json")["sha256"]:
            raise ValueError("Drive prior_evidence.zip does not match the original historical archive")
        members["prior_evidence.zip"]=historical_full
    manifest={}
    part=''')
    files["inputs/prior_archive_identity.json"]=json.dumps({"sha256":manifest["prior_evidence.zip"],"bytes":(BUNDLE/"prior_evidence.zip").stat().st_size}).encode()
    adapt("runner/report.py","Prior Modal measurements and the historical MMLU/BBH comparison are in prior_evidence.zip.","Historical summaries, private-task records, E4/E5 records, transport metrics, and a full original-file hash inventory are in inputs/historical_subset.zip. The earlier bulk raw traffic and captures remain in the separate full package.")
    files["inputs/colab_template.json"]=json.dumps(nb,ensure_ascii=False).encode()
    return files

def build():
    nb=make_cells()
    files=files_to_embed(nb)
    stream=io.BytesIO()
    with tarfile.open(fileobj=stream,mode="w") as tar:
        for n,b in sorted(files.items()):
            h=tarfile.TarInfo(n);h.size=len(b);tar.addfile(h,io.BytesIO(b))
    blob=lzma.compress(stream.getvalue(),preset=6)
    digest=hashlib.sha256(blob).hexdigest()
    cell=next(c for c in nb["cells"] if c["id"]=="embedded-data")
    encoded=base64.b64encode(blob).decode()
    chunks="(\n"+"".join('    "'+encoded[i:i+4096]+'"\n' for i in range(0,len(encoded),4096))+")"
    cell["source"]="".join(cell["source"]).replace('"__STUDY_PAYLOAD__"',chunks).replace("__STUDY_DIGEST__",digest).splitlines(True)
    TARGET.write_bytes((json.dumps(nb,ensure_ascii=False,indent=1)+"\n").encode())
    print(TARGET,TARGET.stat().st_size,"bytes",len(files),"payload files",digest,flush=True)

if __name__=="__main__":build()
