"""On-provider checkpoints, independent score checks and final verified archive."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid
from common import OUT,ROOT,DATA,read,save,sha
from report import independent_score

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
def columns(label):
    v=label.split("-")
    if v[0]=="quality":return v[1].upper(),{"e3":1008,"e5":12}
    return {"shared":"shared","1.7b":"1.7B","8b":"8B","14b":"14B"}[v[1]],{v[0]:{"transport":30,"live":90,"e4":20,"heldout":1540}[v[0]]}
def quality_reference(source,model,receipts):
    from quality_statistics import analyze
    target=OUT/"report"/(model+"-e3-milestone.json")
    if target.is_file():return
    with tempfile.TemporaryDirectory() as tmp:
        shard=Path(tmp)/"shard0";shard.mkdir()
        for p in receipts:
            r=read(p);f=r["files"][0];raw=source/f["path"]
            if raw.stat().st_size!=f["bytes"] or sha(raw)!=f["sha256"]:raise ValueError("Invalid raw E3 hash")
            if not independent_score(read(raw)):raise ValueError("Independent E3 score disagreed: "+r["key"])
            (shard/(r["key"]+".json")).symlink_to(raw)
        stats=analyze(Path(tmp))
        save(target,dict(utc=stamp(),verified_rows=len(receipts),models=[model],methods=stats))
def inspect(item):
    label,volume=item
    model,stages=columns(label)
    source=Path("/sources")/label
    counts={}
    for s,n in stages.items():
        receipts=list((source/"runs"/model/s/"accepted").rglob("*.json"))
        counts[s]=len(receipts)
        if s=="e3" and len(receipts)==1008:quality_reference(source,model,receipts)
    try:state=json.loads(b"".join(volume.read_file("provider/LATEST.json")))
    except FileNotFoundError:state={}
    except (ValueError,UnicodeError,OSError) as exc:
        return {"counts":counts,"expected":stages,"phase":"checkpoint not yet readable","complete":False,"detail":str(exc)}
    phase=state.get("status",state.get("stage","awaiting worker"))
    return {"counts":counts,"expected":stages,"phase":phase,"complete":phase=="complete" and counts==stages}
def verified_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.is_file():
        if dst.stat().st_size!=src.stat().st_size or sha(src)!=sha(dst):raise ValueError("Overlapping source mismatch: "+str(dst))
        return
    tmp=dst.with_name("."+dst.name+"."+uuid.uuid4().hex+".writing")
    shutil.copyfile(src,tmp)
    if sha(tmp)!=sha(src):raise ValueError("Copy hash mismatch for "+str(src))
    tmp.replace(dst)
def merge(label):
    source=Path("/sources")/label
    marker=OUT/"provenance"/"workers"/label/"merged.json"
    if marker.is_file():return
    for sub in ("runs","models","provider"):
        for path in (source/sub).rglob("*"):
            if path.is_file() and not path.is_symlink():
                dest=(OUT if sub=="runs" else marker.parent)/path.relative_to(source)
                verified_copy(path,dest)
    save(marker,{"utc":stamp(),"source":label})
def run(volumes,dest):
    started=time.monotonic()
    while True:
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda v:v.reload(),volumes.values()))
            stats=dict(zip(volumes,pool.map(inspect,volumes.items())))
        accepted=sum(sum(s["counts"].values()) for s in stats.values())
        target=sum(sum(s["expected"].values()) for s in stats.values())
        if target!=5930:raise ValueError("Incorrect campaign denominator "+str(target))
        row=dict(utc=stamp(),accepted=accepted,expected=target,shards=stats)
        save(OUT/"checkpoints"/(row["utc"]+".json"),row);save(OUT/"checkpoints/LATEST.json",row)
        dest.commit()
        for label,s in stats.items():
            if s["complete"]:merge(label)
        dest.commit()
        if all(s["complete"] for s in stats.values()):
            dest.reload()
            historic=OUT/"prior_evidence.zip"
            if not historic.exists():
                if time.monotonic()-started>23*3600:raise RuntimeError("Waiting for historical artifact")
                time.sleep(60);continue
            pinned=read(ROOT/"PACKAGE_SHA256.json")
            if sha(historic)!=pinned[historic.name]:raise ValueError("Historical archive hash differs")
            if not (ROOT/historic.name).is_file():(ROOT/historic.name).symlink_to(historic)
            for p in Path("/implementation").glob("*.py"):verified_copy(p,OUT/"provenance"/"modal"/p.name)
            from report import archive
            artifact=archive()
            destdir=OUT/"exports";destdir.mkdir(exist_ok=True)
            verified_copy(artifact,destdir/artifact.name)
            digest=sha(destdir/artifact.name)
            save(destdir/"FINAL.json",dict(utc=stamp(),file=artifact.name,sha256=digest,bytes=artifact.stat().st_size,verified=read(OUT/"report/coverage.json").get("complete",False)))
            dest.commit()
            if not read(destdir/"FINAL.json")["verified"]:raise RuntimeError("Final verification requires review")
            return
        if time.monotonic()-started>=23*3600:
            return
        time.sleep(1200)

