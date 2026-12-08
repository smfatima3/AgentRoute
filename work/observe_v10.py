"""Read-only progress projections. Full raw records remain in the experiment volume."""
import json,subprocess,sys,time
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent
OUT=BASE/'outputs/agentroute_v10_evidence'
REMOTE=r'''
import json,hashlib
from pathlib import Path
root=Path('/work/project/results');files={}
keep=['id','seed','dataset','method','split','status','quality','format_ok','usage_complete','total_online_tokens',
      'wall_s','inference_wall_s','peer_payload_bytes','answer_health','local_decision','started_unix_s','ended_unix_s']
for p in root.glob('*/*.json'):
 b=p.read_bytes();r=json.loads(b)
 if p.name!='job.json':
  r={**{k:r[k] for k in keep if k in r},
     'calls':[{k:v for k,v in c.items() if k not in ['messages','response_text']} for c in r['calls']],
     'routes':r['routes'],'deliveries':[{k:v for k,v in d.items() if k!='text'} for d in r['deliveries']],
     '_source_record_sha256':hashlib.sha256(b).hexdigest(),'_projection_only':True}
 files[p.relative_to(root).as_posix()]=r
print(json.dumps(files))
'''

def main():
    session=Path(json.loads((OUT/'latest_pilot.json').read_text())['session'])
    dest=session.parent/'live_projection';dest.mkdir(exist_ok=True)
    while True:
        state=json.loads(session.read_text())
        if state['status'] not in ['running','loading']:break
        try:
            sb=modal.Sandbox.from_id(state['cpu_sandbox'])
            process=sb.exec('python','-c',REMOTE,timeout=30)
            data=process.stdout.read()
            if process.wait():raise RuntimeError('Snapshot extraction failed')
            for relative,row in json.loads(data).items():
                path=(dest/relative).resolve()
                if not path.is_relative_to(dest.resolve()):raise ValueError('Invalid remote path')
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(row),encoding='utf-8')
            subprocess.run([str(BASE/'work/v10_venv/Scripts/python.exe'),
                str(BASE/'work/agentroute_v10_evidence/scripts/analyze_evidence.py'),
                '--results',str(dest),'--output',str(session.parent/'live_statistics.json')],check=True)
        except Exception as exc:print(json.dumps({'snapshot_error':type(exc).__name__}),flush=True)
        time.sleep(120)
    print('Observer finished; full export is authoritative.',flush=True)
if __name__=='__main__':main()
