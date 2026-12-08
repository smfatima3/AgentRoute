"""Export the Experiment 3 milestone after both provider shards stop and the cloud audit passes."""
import concurrent.futures,hashlib,json,time
from pathlib import Path
import modal
from quality_statistics import analyze
root=Path(__file__).resolve().parents[2];out=root/'outputs/agentroute_five_experiments';dest=out/'experiment3'
def harvest(i):
    reg=json.loads((out/f'quality_shard_{i}.json').read_text())
    sb=modal.Sandbox.from_id(reg['sandbox']);vol=modal.Volume.from_name(reg['volume'])
    if sb.poll() != 0:raise RuntimeError('Quality worker still active or failed')
    folder=dest/f'shard{i}';folder.mkdir(exist_ok=True,parents=True)
    for e in vol.iterdir('/'):
        if e.path.endswith('.json'):
            target=folder/e.path
            if not target.exists():
                raw=b''.join(vol.read_file(e.path))
                assert len(raw)==e.size
                json.loads(raw);temp=target.with_suffix('.partial');temp.write_bytes(raw);temp.replace(target)
    assert json.loads((folder/'complete.json').read_text())['attempts']==504
def main():
    vol=modal.Volume.from_name('agentroute-five-milestones-v1')
    until=time.monotonic()+14500
    while True:
        names={e.path for e in vol.iterdir('/')}
        if 'quality-summary.json' in names:break
        for p in out.glob('quality_shard_*.json'):
            reg=json.loads(p.read_text());code=modal.Sandbox.from_id(reg['sandbox']).poll()
            if code not in (None,0):raise RuntimeError(f'{p.stem} exited {code}')
        if time.monotonic()>until:raise TimeoutError('Private quality audit has not closed')
        time.sleep(55)
    cloud=json.loads(b''.join(vol.read_file('quality-summary.json')))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(harvest,range(2)))
    report=analyze(dest);assert cloud==report
    (dest/'quality-summary.json').write_text(json.dumps(report,indent=2))
    files={p.relative_to(dest).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('shard*/*.json')}
    (dest/'sha256.json').write_text(json.dumps(files,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
