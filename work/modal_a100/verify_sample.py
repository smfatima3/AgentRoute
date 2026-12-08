"""Verify one committed observation per selected live worker against its stored bytes."""
import concurrent.futures
import json
from pathlib import Path
import modal
from launch import registry,record
code="""
import json,sys
from common import OUT,verify_receipt,read,plan
from report import independent_score,pcap_bytes
stage,model=sys.argv[1:]
paths=sorted((OUT/'runs'/model/stage/'accepted').rglob('*.json'))
if not paths:
    print(json.dumps({'receipts':0}))
else:
    r=verify_receipt(paths[0],deep=True)
    assert r['key'] in plan(stage,model)
    row=read(OUT/r['files'][0]['path'])
    result={'receipts':len(paths),'sample_key':r['key'],'reference_hashes':{i['path']:i['sha256'] for i in r['files']}}
    if stage=='e3':
        result['score_agrees']=independent_score(row)
        assert result['score_agrees']
    if stage=='transport':
        result.update(ip_bytes=pcap_bytes(OUT/r['files'][1]['path']),outstanding=row['unfinished'],scheduled=row['scheduled'])
        assert result['ip_bytes']>0 and result['outstanding']==0 and result['scheduled']>=1000
    if stage in ('e4','live'):
        result.update(offered=row['offered'],events=len(row['events']))
        assert result['events']==result['offered']
    print(json.dumps(result))
"""
def verify(p):
    r=json.loads(p.read_text())
    stage=r["panels"][0]
    sb=modal.Sandbox.from_id(r["id"])
    if sb.poll() is not None:return
    proc=sb.exec("python3","-c",code,stage,r["model"])
    data=proc.stdout.read()
    if proc.wait()!=0:raise RuntimeError(proc.stderr.read()[-1800:])
    row=json.loads(data)
    if row["receipts"]:
        base=registry/"checks";base.mkdir(exist_ok=True)
        record(base/(p.stem+".json"),row)
    print(p.stem.rsplit("dec01-",1)[-1],row.get("sample_key"),row["receipts"],flush=True)
if __name__=="__main__":
    files=[p for p in registry.glob("agentroute-paper-a100-dec01-*.json") if not p.name.endswith(".allocated.json")]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(verify,files))

