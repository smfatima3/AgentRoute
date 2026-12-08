"""Generate the runnable SageMaker handoff without embedding account credentials."""
import ast
import hashlib
import json
from pathlib import Path

src = Path(__file__).resolve().parent
dst = src.parents[1] / "outputs/sagemaker_test1/AgentRoute_Pending_Experiments.ipynb"
cells = []

def cell(kind, body):
    entry = dict(id=f"study-{len(cells):02}", cell_type=kind, metadata={}, source=body.strip().splitlines(keepends=True))
    if kind == "code":
        ast.parse(body)
        entry.update(execution_count=None, outputs=[])
    cells.append(entry)

md=lambda s:cell("markdown",s)
code=lambda s:cell("code",s)
md("""# Finish the AgentRoute experiments on test1
Choose a Python kernel and **Run All Cells**. Run from the existing AgentRoute study directory. The launch cell attaches to active jobs or starts the pending work. The status cell can be rerun independently after the setup cell.

The 270 live systems cells (E1/E2) and 1,008 private evaluations (E3) already have frozen evidence. This notebook checks those results, runs the E5 interruption and recovery test, and resumes E4 fault injection and physical transport. Prior Modal observations and new AWS observations are counted separately. Keep the instance running while workers are active. Closing the browser leaves the workers running.""")
code("""
import fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path.home() / 'SageMaker' / 'AgentRoute_2026_11_25'
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
def read(p): return json.loads(Path(p).read_text())
def held(name):
    with (ROOT/'runs'/name).open('a') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False
def start(script, args, log):
    with open(ROOT/'logs'/log,'ab') as f:
        job=subprocess.Popen([sys.executable,'-u',script,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    print(f'{script} submitted as PID {job.pid}. Log: logs/{log}')
required=['study/transport_input.json','study/e4-prior-index.json','study/experiment3.tar.gz','study_peer_client.py','peer_runs.py','aws_gpu.py','transport_aws.py','checkpoints/frozen-image-ready','weights/model/config.json','peer-verification-public.pem']
missing=[p for p in required if not Path(p).is_file()]
if missing: raise RuntimeError('Missing from the prepared test1 directory: '+', '.join(missing))
print('Study directory:', ROOT)
""")
md("## 1. Verify completed work")
code("""
archive=ROOT/'study/experiment3.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='83afb546b21fdce7b28c2df105e75e6dbe9e1f0fc8f447c4d0726aa0367fea77'
subprocess.run([sys.executable,'work/five_experiments/summarize_live_panel.py'],check=True)
out=ROOT/'outputs/agentroute_five_experiments'
paired=read(out/'E12_LIVE_PAIRED.json')
assert paired==read('E12_LIVE_PAIRED.json') and paired['cells']==270
subprocess.run([sys.executable,'work/five_experiments/independent_score_audit.py'],check=True)
audit=read(out/'E5_INDEPENDENT_SCORE_AUDIT.json')
assert audit['raw_records_verified']==1008 and not audit['gold_or_vote_disagreements']
print('Verified 270 live cells and 1,008 archived evaluations.')
""")
md("## 2. Prepare the pending experiment runners\nThe code below installs the study-specific launch scripts in this folder. Existing results and failed attempts stay on disk.")
gpu=(src/'frozen_gpu.py').read_text()
# avoid destroying pre-interrupt partial data on an unexpected termination
gpu=gpu.replace('if not (output/"interrupt.json").exists():','if not (output/"interrupt.json").exists() and list(output.glob("row-*.json")):\n                    output.rename(output.with_name("e5-partial-"+str(time.time_ns())))\n                if not (output/"interrupt.json").exists():')
remaining=(src/'run_remaining.py').read_text().replace('root/"frozen_gpu.py"','root/"notebook_gpu.py"')
remaining=remaining.replace('e4=stage(', 'e4=0 if all((runs/f"e4-frozen-{m}-{r}"/"complete.json").is_file() for m in ("ordinary","constrained") for r in range(3)) else stage(')
remaining=remaining.replace('for attempt in range(2):','code=0\n        for attempt in range(0 if (runs/"transport/complete.json").exists() else 2):')
launcher=(src/'launch_peer.py').read_text()
launcher=launcher[:launcher.index('here = ')] + '''import time
here=Path.cwd()
out=here
reg=here/"west-peer.json"
if reg.exists():
    old=json.loads(reg.read_text())
    if modal.Sandbox.from_id(old["id"]).poll() is None:
        raise RuntimeError("Existing peer is live but not responding. Retry its health check before replacing it.")
    (here/("west-peer-history-"+str(time.time_ns())+".json")).write_bytes(reg.read_bytes())
tasks=json.loads((here/"study/transport_input.json").read_text())
tag="-"+str(time.time_ns())
''' + launcher[launcher.index('ids = '):]
launcher=launcher.replace('openssl = r"C:\\Program Files\\Git\\usr\\bin\\openssl.exe"','openssl = "openssl"').replace('here/"peer-public.pem"','here/"peer-verification-public.pem"').replace('here/"peer.py"','here/"notebook_receiver.py"')
assert 'Program Files' not in launcher
# use unique immutable filenames only if the installed contents change
sources={'notebook_gpu.py':gpu,'notebook_network.py':remaining,'notebook_receiver.py':(src/'peer.py').read_text(),'notebook_new_peer.py':launcher}
for s in sources.values(): ast.parse(s)
import base64,zlib
blob=base64.b64encode(zlib.compress(json.dumps(sources).encode())).decode()
code("import base64, zlib\nrunners=json.loads(zlib.decompress(base64.b64decode("+repr(blob)+")))\nfor name,source in runners.items():\n    p=ROOT/name\n    if not p.exists() or p.read_text()!=source:\n        tmp=p.with_suffix('.install'); tmp.write_text(source); tmp.replace(p)\nprint('Installed', ', '.join(runners))")
md("""## 3. Launch or resume
E5 uses the original vLLM image on the L40S. E4 shares the GPU lock. E4 and transport take turns on the west-region link to keep the measurements independent. Validated transport cases and saved fault cells are skipped on retries. If the west peer has expired, the cell can start a temporary CPU peer using your Modal credentials. The masked prompts do not save your credentials in the notebook. Run All also works while a previous controller holds its lock.""")
code("""
import getpass
from study_peer_client import Peer
gpu_env=dict(os.environ,DOCKER_HOST='unix://'+str(ROOT/'.containers/socket'))
subprocess.run(['docker','image','inspect','vllm/vllm-openai:v0.8.5'],env=gpu_env,check=True,stdout=subprocess.DEVNULL)
if not Path('runs/e5-frozen/verification.json').exists() and not held('e5-frozen.lock'):
    start('notebook_gpu.py',['e5'],'notebook-e5.log')
else: print('E5 already active or verified.')
def network_complete():
    return Path('runs/transport/complete.json').exists() and all(Path(f'runs/e4-frozen-{mode}-{rep}/complete.json').exists() for mode in ('ordinary','constrained') for rep in range(3))
if held('network-controller.lock') or network_complete():
    print('Network work already active or complete.')
else:
    try: ready=Peer().command('status')['region']=='us-west'
    except (OSError, ValueError, KeyError, subprocess.SubprocessError): ready=False
    if not ready:
        py=ROOT/'.notebook-modal/bin/python'
        if not py.exists(): subprocess.run([sys.executable,'-m','venv',str(py.parents[1])],check=True)
        subprocess.run([str(py),'-m','pip','-q','install','modal==1.6.2'],check=True)
        child=dict(os.environ)
        try:
            for var in ('MODAL_TOKEN_ID','MODAL_TOKEN_SECRET'):
                if not child.get(var): child[var]=getpass.getpass(var+' for the study workspace: ')
            subprocess.run([str(py),'notebook_new_peer.py'],env=child,check=True)
        finally: child.clear()
        for attempt in range(12):
            try:
                if Peer().command('status')['region']=='us-west': break
            except OSError: pass
            time.sleep(5)
        else: raise RuntimeError('Peer failed readiness. Check west-peer.json and rerun this cell.')
    start('notebook_network.py',[],'notebook-network.log')
""")
md("""## 4. Check progress and results
Rerun this cell at any time. Open the logs for a failed stage, correct the reported cause, and rerun the launch cell. The network controller writes a checkpoint every 20 minutes. E5 also saves every repeat and a separate verification receipt. The notebook reports execution coverage independently of whether repeated answers agree.""")
code("""
runs=ROOT/'runs'
prior={x for group in read('AWS_TRANSPORT_INVENTORY.json') for x in group['ids']}
design={r['task_id'] for r in read('study/transport_input.json')['tasks']}
accepted={read(p)['task'] for p in (runs/'transport').glob('accepted-*.json')}
assert len(design)==90 and len(prior)==48 and not(prior & accepted) and (prior|accepted)<=design
fault_prior=read('study/e4-prior-index.json')
fault_cells=list(runs.glob('e4-frozen-*/cell-*.json'))
repeat=list((runs/'e5-frozen').glob('row-*.json'))
verification=runs/'e5-frozen/verification.json'
print('E1/E2  270/270 verified live cells')
print('E3     1,008/1,008 independently checked records')
print(f'E4     {len(fault_prior)} previous + {len(fault_cells)} AWS / 60 fault cells')
print(f'Link   {len(prior)} previous + {len(accepted)} AWS / 90 accepted transport cases')
print(f'E5     {len(repeat)}/12 fresh repeats; final verification: {verification.is_file()}')
if verification.is_file():
    receipt=read(verification)
    print('Matching repeat answers:',sum(x['match_answer'] for x in receipt['results']),'of',len(receipt['results']))
print('Active controllers: GPU',held('e5-frozen.lock'), '| network',held('network-controller.lock'))
for logname in ('notebook-e5.log','notebook-network.log'):
    p=ROOT/'logs'/logname
    if p.exists(): print(logname, p.read_text(errors='replace')[-600:])
if (ROOT/'checkpoints/LATEST.json').exists(): print('Latest checkpoint:',read('checkpoints/LATEST.json'))
""")
nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),language_info=dict(name="python")),cells=cells)
dst.write_text(json.dumps(nb,indent=1),encoding="utf-8")
print(dst, len(cells),dst.stat().st_size)
