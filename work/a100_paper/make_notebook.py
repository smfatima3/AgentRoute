import json
def notebook():
    cells=[]
    def cell(kind,text):
        d=dict(id=f"paper-{len(cells):02}",cell_type=kind,metadata={},source=text.strip().splitlines(True))
        if kind=="code":d.update(outputs=[],execution_count=None)
        cells.append(d)
    md=lambda s:cell("markdown",s)
    code=lambda s:cell("code",s)
    md("""# AgentRoute remaining paper experiments · NVIDIA A100
Extract the full package and open this notebook in its package directory. Read README.md for the study matrix and peer setup. Run the cells in order. Progress survives a closed browser while the Linux host and persistent disk remain available. The final cell exports completed or partial evidence and verifies the ZIP.""")
    md("""## 1. Configure the run
Enter the SSH alias and reachable IPv4 of a distinct Linux CPU receiver for physical transport, E4 and live scaling. The notebook handles the receiver setup over SSH. Leave these fields empty to start the inference-only panels first. Add a mounted independent backup directory to protect results if access to the GPU provider is lost. The historical package is available for download separately from new measurements inside the final archive.""")
    code('''import os, sys, json, time, subprocess, hashlib
from pathlib import Path
from IPython.display import display, FileLink
ROOT = Path.cwd().resolve()
assert (ROOT / "PACKAGE_SHA256.json").is_file(), "Open the notebook from the extracted package folder."
RESULTS = ROOT / "results"             # Change to a persistent mount if needed.
BACKUP_DIR = ""                        # Example: "/mnt/independent-backup/agentroute/results"
PEER_SSH = ""                          # Example: "research-cpu" from ~/.ssh/config
PEER_IPV4 = ""                         # Actual direct address reachable on port 18443
SENDER_LOCATION = ""                   # Actual data center / region of A100 host
PEER_LOCATION = ""                     # Actual data center / region of CPU receiver
PEERS = []                             # Optional: three dicts with ssh, ip, location, one per repetition
GPU = "0"
MODELS = ["1.7B", "8B", "14B"]
STAGES = ["e4", "transport", "e3", "e5", "live", "heldout"]
env = os.environ.copy()
env.update(AGENTROUTE_RESULTS=str(RESULTS.resolve()), AGENTROUTE_BACKUP=BACKUP_DIR,
    AGENTROUTE_PEER_SSH=PEER_SSH, AGENTROUTE_PEER_IP=PEER_IPV4,
    AGENTROUTE_SENDER_LOCATION=SENDER_LOCATION, AGENTROUTE_PEER_LOCATION=PEER_LOCATION,
    AGENTROUTE_PEERS=json.dumps(PEERS), CUDA_VISIBLE_DEVICES=GPU, VLLM_USE_V1="1",
    VLLM_HOST_IP="127.0.0.1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
RESULTS = Path(env["AGENTROUTE_RESULTS"])
runner = str(ROOT/"runner/campaign.py")
gpu_python = ROOT/".envs/gpu/bin/python"
if not (PEER_SSH or PEERS):
    STAGES = [s for s in STAGES if s not in ("e4","transport","live")]
    print("Peer not configured. Network panels remain pending. Configure it and relaunch later.")
print("Enabled", STAGES, MODELS, "Results:", RESULTS)''')
    md("""## 2. Verify package and install
The setup finds Python 3.12 or installs a user-local interpreter with uv, then creates separate GPU and CPU-client environments. The first launch downloads pinned public weights. The NVIDIA driver must support the vLLM CUDA wheel.""")
    code('''import shutil, platform
assert sys.platform == "linux" and platform.machine()=="x86_64", "Use an x86-64 Linux GPU host."
def file_sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
for n, expected in json.loads((ROOT/"PACKAGE_SHA256.json").read_text()).items():
    if file_sha(ROOT/n) != expected: raise RuntimeError(f"Package verification failed: {n}")
python312 = sys.executable if sys.version_info[:2]==(3,12) else shutil.which("python3.12")
if not python312:
    uv=shutil.which("uv")
    if not uv:
        toolenv=ROOT/".envs/bootstrap"
        subprocess.run([sys.executable,"-m","venv",str(toolenv)],check=True)
        subprocess.run([toolenv/"bin/python","-m","pip","install","uv"],check=True)
        uv=str(toolenv/"bin/uv")
    subprocess.run([uv,"python","install","3.12"],check=True)
    python312=subprocess.check_output([uv,"python","find","3.12"],text=True).strip()
for group in (["gpu","client"] if "heldout" in STAGES else ["gpu"]):
    subprocess.run([python312, runner, "setup", "--env",group], env=env, check=True)
print("Verified package and environments.")''')
    md("""## 3. Launch or resume
Use the same persistent results folder on retry. Completed receipts are reused. Stage failures retain raw attempts and are listed under results/logs. Each link experiment owns the receiver while it runs.""")
    code('''import fcntl
def active():
    RESULTS.mkdir(parents=True,exist_ok=True)
    with (RESULTS/"controller.lock").open("a") as f:
        try: fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False
if not STAGES: print("Select a stage with the required resources.")
elif active(): print("A controller is already running.")
else:
    logs=RESULTS/"logs"; logs.mkdir(parents=True,exist_ok=True)
    log=logs/f"controller-{time.time_ns()}.log"
    with log.open("ab") as f:
        process=subprocess.Popen([gpu_python,runner,"run","--stages",*STAGES,"--models",*MODELS],
            env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    for _ in range(100):
        if active() or process.poll() is not None: break
        time.sleep(.1)
    if process.poll() is not None and process.returncode: print(log.read_text(errors="replace")[-3000:])
    print("Controller PID",process.pid,"log",log)''')
    md("""## 4. View progress
Counts use accepted experiment units. A transport case also requires a verified capture. The raw journal and attempt logs can grow before the first receipt appears.""")
    code('''subprocess.run([sys.executable,runner,"status"],env=env,check=True)
latest=RESULTS/"checkpoints/LATEST.json"
if latest.exists(): print("Latest checkpoint",json.loads(latest.read_text())["utc"])''')
    md("""## 5. Wait for the selected work
Run All waits here. It is safe to close the browser and reopen later. The final cell can also wait for a detached controller after a notebook restart.""")
    code('''while active():
    time.sleep(30)
print("Controller has exited. Continue to export.")''')
    md("""## 6. Save and download the results ZIP
The final cell waits for the writer, audits identities, checksums and coverage, computes statistics, and verifies every archived file before publishing a link. Partial exports list all missing units. You can rerun Configuration and this cell after an interrupted run. Keep the ZIP and SHA-256 sidecar outside the GPU provider.""")
    code('''import fcntl
RESULTS.mkdir(parents=True,exist_ok=True)
with (RESULTS/"controller.lock").open("a") as handle:
    fcntl.flock(handle, fcntl.LOCK_SH)
    fcntl.flock(handle, fcntl.LOCK_UN)
job=subprocess.run([sys.executable,runner,"export"],cwd=ROOT,env=env,text=True,capture_output=True)
if job.returncode: raise RuntimeError(job.stderr[-5000:] or job.stdout[-5000:])
package=Path(job.stdout.strip().splitlines()[-1])
print((RESULTS/"report/RESULTS.md").read_text())
print("Verified archive",package.name, f"({package.stat().st_size/1024**2:.1f} MiB)")
display(FileLink(package.relative_to(ROOT).as_posix()))
display(FileLink(package.with_suffix(".zip.sha256").relative_to(ROOT).as_posix()))''')
    return dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"display_name":"Python 3.12 (A100 host)","language":"python","name":"python3"},"language_info":{"name":"python"}},cells=cells)
