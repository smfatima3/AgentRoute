"""Preserve feasibility data, retain calibrated shared loads, shorten only allowed timing."""
import json,subprocess,sys,time
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11/transport'
oldpath=Path(json.loads((OUT/'latest_run.json').read_text())['session']);state=json.loads(oldpath.read_text())
sb=modal.Sandbox.from_id(state['hosts'][0]['id'])
protocol=sb.filesystem.read_text('/work/host/replay/protocol.json')
(OUT/'calibration_reuse.json').write_text(protocol,encoding='utf-8')
script="""import os,signal
from pathlib import Path
matches=[]
for path in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  cmd=path.read_bytes().split(b'\\0')
  if b'/app/replay.py' in cmd and b'--scope' in cmd:matches.append(int(path.parent.name))
 except (FileNotFoundError,PermissionError):pass
if len(matches)!=1:raise RuntimeError('Expected exactly one owned replay process')
print('Stopping owned replay PID',matches[0]);os.kill(matches[0],signal.SIGINT)
"""
proc=sb.exec('python','-c',script,timeout=30);print(proc.stdout.read());assert proc.wait()==0
(OUT/'TIMING_REVISION.json').write_text(json.dumps({'reason':'Complete remaining matrix within original wall deadline after user interruption',
 'prior_run':str(oldpath),'changed':'60-second minimum when 1000 arrivals cannot be attained within 180 seconds; otherwise aim 1000, minimum60',
 'unchanged':['source payloads','routing algorithms','calibrated shared offered loads','three repetitions','query/deadline limits','CPU allocation caps'],
 'prior_data_retained':True,'classification':'Previous run is calibration/feasibility, excluded from final three-repeat comparison','created_unix_s':time.time()},indent=2))
deadline=time.time()+300
while True:
 old=json.loads(oldpath.read_text())
 if all(h.get('stopped') for h in old['hosts']):break
 if time.time()>deadline:raise RuntimeError('Do not create new hosts until old hosts stop')
 time.sleep(5)
# New fixed timing was declared before this new matrix; old raw data remain exported.
subprocess.run([sys.executable,str(BASE/'work/run_compact_transport.py')],cwd=BASE,check=True)
