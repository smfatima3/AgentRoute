"""Independent semantic checks on every record in the verified E3 archive."""
import collections,hashlib,io,json,re,tarfile
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'outputs/agentroute_five_experiments'
archive=out/'experiment3_verified/experiment3.tar.gz'
def final(text):
    found=re.findall(r'^\s*(?:FINAL(?: ANSWER)?|ANSWER)\s*:\s*(.*?)\s*$',text,re.I|re.M)
    s=found[-1] if found else (text.strip() if '\n' not in text.strip() else '')
    m=re.fullmatch(r'\(?([A-D])\)?[.]?',s.strip(),re.I)
    return m[1].upper() if m else None
def audit():
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest=='83afb546b21fdce7b28c2df105e75e6dbe9e1f0fc8f447c4d0726aa0367fea77'
    mismatches=[];seen=set();by=collections.defaultdict(list)
    with tarfile.open(archive) as tar:
        stats=json.load(tar.extractfile('quality-summary.json'))
        for member in tar:
            if not re.fullmatch(r'shard[01]/\d+-\d+-[a-z_]+\.json',member.name):continue
            r=json.load(tar.extractfile(member));key=r['question'],r['seed'],r['method']
            assert key not in seen;seen.add(key)
            init=[final(x['text']) for x in r['initial']];last=[final(x['text']) for x in r['revised']]
            votes=[a or b for a,b in zip(last,init)]
            counts=collections.Counter(v for v in votes if v)
            pred=max(counts,key=lambda v:(counts[v],init.count(v),-votes.index(v))) if counts else None
            prompts='\n'.join(x['prompt'] for x in r['initial'])
            idx=re.search(r'Your record: The lookup index is (\d)\.',prompts)[1]
            table=re.search(r'Your record: The table maps ([^.]+)\.',prompts)[1]
            gold=dict(x.split(' to ') for x in table.split(', '))[idx]
            tokens=sum(x['input_tokens']+x['output_tokens'] for x in r['initial']+r['revised'])
            if (pred==gold)!=r['correct'] or gold!=r['gold'] or pred!=r['vote']['selected_answer']:mismatches.append(key)
            by[key[2]].append((pred==gold,tokens))
    assert len(seen)==1008
    for method,rows in by.items():
        assert sum(v[0] for v in rows)==stats[method]['correct'] and sum(v[1] for v in rows)/len(rows)==stats[method]['mean_tokens']
    result=dict(archive_sha256=digest,raw_records_verified=len(seen),methods_verified=len(by),gold_or_vote_disagreements=mismatches,parser='independent implementation from raw initial and revised texts; derive gold from prompt clues')
    (out/'E5_INDEPENDENT_SCORE_AUDIT.json').write_text(json.dumps(result,indent=2))
    assert not mismatches,mismatches[:3]
if __name__=='__main__':audit()
