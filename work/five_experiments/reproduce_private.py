"""Reproduce the closed E3 archive and a fixed live subset across an interrupted run."""
import hashlib,itertools,json,os,sys,tarfile
from pathlib import Path
from private_quality import ROOT,trial,save
from quality_statistics import analyze

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    phase=sys.argv[1]
    archive=Path('/study/experiment3.tar.gz')
    if digest(archive)!='83afb546b21fdce7b28c2df105e75e6dbe9e1f0fc8f447c4d0726aa0367fea77':
        raise ValueError('Frozen archive mismatch')
    restored=Path('/tmp/original')
    with tarfile.open(archive) as bundle:
        bundle.extractall(restored,filter='data')
    reproduced=analyze(restored)
    assert reproduced==json.loads((restored/'quality-summary.json').read_text())
    plan=[(q,m) for q,m in itertools.product(range(4),('cascade','dense','no_comm'))]
    marker=ROOT/'interrupt.json'
    if phase=='interrupt':
        assert not marker.exists() and not list(ROOT.glob('row-*.json'))
    elif phase=='resume':
        originals=json.loads(marker.read_text())['hashes']
        assert len(originals)==2 and all(digest(ROOT/name)==h for name,h in originals.items())
    else:raise ValueError(phase)
    from vllm import LLM
    engine=LLM(model='/weights/model',max_model_len=4096,gpu_memory_utilization=.80,enforce_eager=True,enable_prefix_caching=False,dtype='bfloat16')
    tok=engine.get_tokenizer()
    for q,method in plan:
        key=f'row-{q}-{method}.json';path=ROOT/key
        if path.exists():continue
        save(path,trial(engine,tok,q,4,17,method))
        if phase=='interrupt' and len(list(ROOT.glob('row-*.json')))==2:
            save(marker,{'hashes':{p.name:digest(p) for p in ROOT.glob('row-*.json')}})
            os._exit(75)
    results=[]
    for q,method in plan:
        r=json.loads((ROOT/f'row-{q}-{method}.json').read_text())
        orig,=restored.glob(f'shard*/{q}-17-{method}.json')
        first=json.loads(orig.read_text())
        results.append(dict(q=q,method=method,match_answer=first['vote']['selected_answer']==r['vote']['selected_answer'],original_correct=first['correct'],repeat_correct=r['correct']))
    assert all(digest(ROOT/name)==h for name,h in originals.items())
    save(ROOT/'verification.json',dict(raw_archive_sha256=digest(archive),old_statistics_reproduced=True,interrupted_records_preserved=True,distinct_repeat_records=len(results),total_model_calls=sum(len(r['initial'])+len(r['revised']) for r in (json.loads(p.read_text()) for p in ROOT.glob('row-*.json'))),results=results))
if __name__=='__main__':main()
