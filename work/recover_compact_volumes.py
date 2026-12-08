"""Read committed evidence directly from existing volumes; never allocate compute."""
import concurrent.futures,hashlib,json,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
DEST=OUT/'salvage_20261030'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,r):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
def recover(label,volume,prefix):
    root=DEST/label;root.mkdir(parents=True,exist_ok=True)
    entries=[e for e in volume.iterdir(prefix,recursive=True) if str(e.type).endswith('FILE') or getattr(e.type,'name','')=='FILE' or int(e.type)==1]
    print(json.dumps({'volume':label,'files':len(entries),'listed_bytes':sum(e.size for e in entries)}),flush=True)
    if not entries:raise RuntimeError('No committed files found')
    def get(entry):
        remote=entry.path.lstrip('/');path=(root/remote).resolve()
        # Windows may add the extended-length prefix during resolution of long paths.
        canonical=Path(str(path).removeprefix('\\\\?\\'))
        canonical_root=Path(str(root.resolve()).removeprefix('\\\\?\\'))
        if not canonical.is_relative_to(canonical_root):raise RuntimeError('Unsafe volume path: '+repr(remote))
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raw=path.read_bytes()
        else:
            raw=b''.join(volume.read_file(entry.path));temp=path.with_suffix(path.suffix+'.download');temp.write_bytes(raw);temp.replace(path)
        if len(raw)!=entry.size:raise RuntimeError('Committed file size differs: '+remote)
        return remote,{'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    manifest={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for i,(name,info) in enumerate(pool.map(get,entries),1):
            manifest[name]=info
            if i%100==0:print(json.dumps({'volume':label,'downloaded':i,'total':len(entries)}),flush=True)
    save(root/'DOWNLOAD_MANIFEST.json',manifest)
    archive=DEST/(label+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in manifest:z.write((root/name).resolve(),name)
        z.writestr('DOWNLOAD_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(archive) as z:
        for name,info in manifest.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=info['sha256']:raise RuntimeError('Archive integrity failure')
    result={'label':label,'volume_id':volume.object_id,'root':str(root),'archive':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'files':len(manifest),'verified':True,'scope':'Locally verified download of committed persistent-volume contents after interrupted exports; not proof uncommitted writes survived.'}
    save(DEST/(label+'_verification.json'),result);return result
def main():
    DEST.mkdir(parents=True,exist_ok=True);states=[]
    for p in list((OUT/'runs').glob('*/session.json'))+list((OUT/'transport/runs').glob('*/session.json')):
        state=read(p)
        ids=[state[k] for k in ['gpu_sandbox','cpu_sandbox'] if state.get(k)]+[h['id'] for h in state.get('hosts',[])]
        for id in ids:
            try:
                sb=modal.Sandbox.from_id(id);status=sb.poll();states.append({'id':id,'exit_code':status,'running':status is None})
            except Exception as e:states.append({'id':id,'error_type':type(e).__name__})
    save(DEST/'RESOURCE_STATUS.json',{'checked_utc':datetime.now(timezone.utc).isoformat(),'resources':states});print(json.dumps(states),flush=True)
    jobs=[('quality',modal.Volume.from_name('agentroute-compact-v11-20261030t053602-resume'),'project'),
        ('transport_host0',modal.Volume.from_id('vo-sSwjYoZvtG2FyMUAaBjjik'),'host'),
        ('transport_host1',modal.Volume.from_id('vo-NjWgjezE3JSqTYasqc2K2k'),'host')]
    results=[]
    for label,volume,prefix in jobs:results.append(recover(label,volume,prefix))
    save(DEST/'RECOVERY_EXPORT.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'new_compute_allocated':False,'exports':results})
    print(json.dumps({'recovered':results}),flush=True)
if __name__=='__main__':main()
