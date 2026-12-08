"""Export completed development traces, then run CPU scaling alongside recovery."""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11';state=json.loads(Path(json.loads((OUT/'recovery_run.json').read_text())['session']).read_text())
sb=modal.Sandbox.from_id(state['cpu_sandbox']);dest=OUT/'transport';dest.mkdir(exist_ok=True)
script="""import hashlib,json,zipfile
from pathlib import Path
root=Path('/work/project');manifest={}
with zipfile.ZipFile('/work/development_source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for path in root.rglob('*'):
  if not path.is_file():continue
  rel=path.relative_to(root);parts=rel.parts
  include=parts[0] in ['agentroute','configs','scripts','compact_data'] or str(rel)=='MANIFEST.sha256.json' or str(rel)=='setup/main_freeze.json' or (parts[0]=='results' and len(parts)>1 and parts[1].startswith('development_'))
  if include and '__pycache__' not in parts and path.suffix!='.pyc':
   raw=path.read_bytes();name=rel.as_posix();manifest[name]=hashlib.sha256(raw).hexdigest();z.writestr(name,raw)
 z.writestr('SNAPSHOT.sha256.json',json.dumps(manifest))
print('Development snapshot complete')
"""
proc=sb.exec('python','-c',script,timeout=120)
print(proc.stdout.read());assert proc.wait()==0
raw=sb.filesystem.read_bytes('/work/development_source.zip');archive=dest/'development_source.zip';archive.write_bytes(raw)
source=BASE/'work/compact_development_snapshot';source.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
 manifest=json.loads(z.read('SNAPSHOT.sha256.json'))
 for name,sha in manifest.items():
  content=z.read(name);assert hashlib.sha256(content).hexdigest()==sha
  path=(source/name).resolve();assert path.is_relative_to(source.resolve());path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
subprocess.run([str(BASE/'work/v10_venv/Scripts/python.exe'),str(BASE/'work/compact_transport/prepare.py'),'--scope','development_scaling',
 '--project',str(source),'--output',str(dest/'trace_bundle.json')],cwd=BASE,check=True)
subprocess.run([sys.executable,str(BASE/'work/run_compact_transport.py')],cwd=BASE,check=True)
