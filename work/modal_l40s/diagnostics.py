"""Check active senders for fatal attempt records and validated transport calibrations."""
import json
from concurrent.futures import ThreadPoolExecutor
import modal
from base_images import APP,RESOURCE_DIR
from datetime import datetime,timezone
from observe import inventory, read
from submit import write

INSPECT = """from pathlib import Path
import json
p=Path('/evidence')
status=p/'provider/LATEST.json'
r=json.loads(status.read_bytes()) if status.is_file() else {}
cal=[]
for q in p.glob('runs/shared/transport/attempts/*/validation.json'):
    try:
        z=json.loads(q.read_bytes())
        cal.append({k:z[k] for k in ('passed','added_ms','upload_mbit_s')})
    except (ValueError, KeyError):pass
print(json.dumps(dict(state=r.get('state'),phase=r.get('method') or r.get('stage'),accepted=len(list(p.glob('runs/*/*/accepted/**/*.json'))),fatal_records=len(list(p.glob('provider/*/failure.json'))),calibration=cal)))"""

def examine(row):
    label=row['name'].removeprefix(APP+'-')
    try:
        worker=modal.Sandbox.from_id(row['id'])
        process=worker.exec('python3','-c',INSPECT,timeout=30)
        data=process.stdout.read()
        if process.wait()!=0:
            return label,{'inspection':'worker already exited or could not be read'}
        return label,{'id':row['id'],**json.loads(data)}
    except Exception as exc:
        return label,{'inspection':type(exc).__name__}

if __name__=="__main__":
    resources=inventory(read(RESOURCE_DIR/'initial-allocations.json')['app_id'])
    senders=[r for r in resources if r['started'] and not r['ended'] and not r['name'].endswith('-peer') and '-weights-' not in r['name']]
    with ThreadPoolExecutor(8) as pool:
        results=dict(pool.map(examine,senders))
    now=datetime.now(timezone.utc)
    out=RESOURCE_DIR/'checkpoints';out.mkdir(exist_ok=True)
    write(out/(now.strftime('%Y%m%dT%H%M%SZ')+'-health.json'),dict(utc=now.isoformat(),workers=results))
    for label,r in results.items():
        print(label,r.get('state'),r.get('phase'),r.get('accepted'),'fatal',r.get('fatal_records'),r.get('calibration',[]),r.get('inspection',''))

