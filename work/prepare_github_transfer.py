"""Create a public research snapshot and verified data archives; never delete sources."""
import collections,hashlib,json,re,shutil,time,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];REPO=BASE/'work/AgentRoute_publish';ASSETS=BASE/'work/github_transfer_assets'
OUT=BASE/'outputs';SRC=BASE/'work/agentroute_v12'
SECRET=re.compile(rb'(?<![A-Za-z0-9])(?:(?:ak|as)-[A-Za-z0-9]{18,}|gh[pousr]_[A-Za-z0-9]{25,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{30,})')
BAD=[];inventory=[]
def scan(raw,name):
 if SECRET.search(raw):BAD.append(str(name))
def copy(src,dst):
 raw=src.read_bytes();scan(raw,src);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
 inventory.append({'source':str(src.relative_to(BASE)),'repository_path':dst.relative_to(REPO).as_posix(),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
def tree(src,dst,exclude=()):
 for p in sorted(src.rglob('*')):
  if p.is_file() and not any(part in {'.git','__pycache__','.pytest_cache',*exclude} for part in p.relative_to(src).parts):copy(p,dst/p.relative_to(src))
def archive(folder,target):
 manifest={};target.parent.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(folder.rglob('*')):
   if not p.is_file() or '__pycache__' in p.parts:continue
   raw=p.read_bytes();scan(raw,p);rel=p.relative_to(BASE).as_posix();manifest[rel]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
   if p.suffix.lower()=='.zip':
    with zipfile.ZipFile(p) as nested:
     for entry in nested.infolist():
      if not entry.is_dir():scan(nested.read(entry),str(p)+'!'+entry.filename)
   z.writestr(rel,raw)
  z.writestr('TRANSFER_MANIFEST.json',json.dumps(manifest,indent=2))
 with zipfile.ZipFile(target) as z:
  if z.testzip():raise RuntimeError('Archive CRC failure')
  for path,record in manifest.items():
   if hashlib.sha256(z.read(path)).hexdigest()!=record['sha256']:raise RuntimeError('Archive hash failure')
 return {'file':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'bytes':target.stat().st_size,'files':len(manifest),'scope':folder.relative_to(BASE).as_posix(),'verified':True}
def main():
 ASSETS.mkdir(parents=True,exist_ok=True)
 # Current executable package, provenance-critical fitted state, and pinned baseline source.
 tree(SRC/'package',REPO/'work/agentroute_v12/package',exclude=('imported_v9',))
 old=SRC/'package/imported_v9'
 for name in ['agentroute','checkpoints','data']:
  if (old/name).exists():tree(old/name,REPO/'work/agentroute_v12/package/imported_v9'/name)
 for p in SRC.glob('*.py'):copy(p,REPO/'work/agentroute_v12'/p.name)
 for name in ['AGENTS.md','EXPERIMENT_GUIDE.md','campaign_spec.json','INPUT_EVIDENCE_STATUS.json']:
  if (SRC/name).exists():copy(SRC/name,REPO/'work/agentroute_v12'/name)
 for name in ['tests','tools']:tree(SRC/name,REPO/'work/agentroute_v12'/name)
 helpers=BASE/'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9/modal_runner'
 tree(helpers,REPO/helpers.relative_to(BASE))
 copy(BASE/'work/authenticated_modal.py',REPO/'work/authenticated_modal.py')
 tree(BASE/'work/v12_guide',REPO/'docs/execution_guide')
 stats=Path(json.loads((OUT/'agentroute_v12_completion/STATISTICS_LATEST.json').read_text())['path'])
 tree(stats,REPO/'results/quality')
 for name in ['campaign.lock.json','source_lock.json','protocol.json','REUSE_AUDIT.json','ACTIVE_SCOPE.json','STAGE_INVENTORY.json','PHYSICAL_RUN.json','PHYSICAL_STATUS_LATEST.json','FINISH_V2_OBSERVATION.json']:
  path=OUT/'agentroute_v12_completion'/name
  if not path.exists():path=OUT/'agentroute_v12_completion/analysis_inputs'/name
  if path.exists():copy(path,REPO/'results/provenance'/name)
 # Every local result directory is retained as a version-labelled release asset.
 assets=[]
 for folder in sorted(OUT.iterdir()):
  if folder.is_dir():
   asset=ASSETS/(folder.name+'.zip');assets.append(archive(folder,asset));print(json.dumps(assets[-1]),flush=True)
  elif folder.suffix=='.zip':
   target=ASSETS/folder.name
   if target.name in {a['file'] for a in assets}:continue
   raw=folder.read_bytes()
   with zipfile.ZipFile(folder) as z:
    for e in z.infolist():
     if not e.is_dir():scan(z.read(e),str(folder)+'!'+e.filename)
   target.write_bytes(raw);assets.append({'file':target.name,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'scope':str(folder.relative_to(BASE)),'verified':True})
 (REPO/'data').mkdir(exist_ok=True)
 (REPO/'data/RELEASE_ASSETS.json').write_text(json.dumps({'created_unix_s':time.time(),'status':'PREPARED_NOT_UPLOADED','assets':assets},indent=2))
 (REPO/'data/SOURCE_TRANSFER_MANIFEST.json').write_text(json.dumps(inventory,indent=2))
 (ASSETS/'SECRET_SCAN.json').write_text(json.dumps({'files_flagged':BAD,'status':'FAILED' if BAD else 'PASSED','note':'Pattern scan of staged source, raw result files and first-level ZIP contents; no credentials printed.'},indent=2))
 if BAD:raise RuntimeError('Potential secrets detected; inspect SECRET_SCAN.json paths before upload')
 print(json.dumps({'status':'PREPARED_NOT_UPLOADED','assets':len(assets),'source_files':len(inventory),'asset_bytes':sum(a['bytes'] for a in assets),'secret_scan':'PASSED'}),flush=True)
if __name__=='__main__':main()
