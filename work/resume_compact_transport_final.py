"""Preserve later completed repetitions from existing volumes, then resume missing cells."""
import hashlib,json,subprocess,sys
from pathlib import Path
import modal
from recover_compact_volumes import BASE,OUT,DEST,recover
def main():
    trans=OUT/'transport';previous=OUT/'transport/runs/20261030T105939/session.json';state=json.loads(previous.read_text())
    if not all(h.get('stopped') for h in state['hosts']):raise RuntimeError('Prior hosts not stopped')
    exports=[]
    for i,h in enumerate(state['hosts']):exports.append(recover('transport_105939_host'+str(i),modal.Volume.from_id(h['volume']),'host'))
    root=Path(exports[0]['root'])/'host/replay';protocol=json.loads((root/'protocol.json').read_text())
    path=trans/'completed_scaling_cells.json';data=json.loads(path.read_text())
    if data['source_bundle_sha256']!=protocol['bundle_sha256'] or data['rates']!=protocol['rates']:raise RuntimeError('Different frozen replay inputs')
    old=trans/'completed_scaling_cells_before_final_resume.json'
    if not old.exists():old.write_bytes(path.read_bytes())
    for p in (root/'cells').glob('*/summary.json'):
        name=p.parent.name;expected=hashlib.sha256(p.read_bytes()).hexdigest()
        if name in data['cells'] and data['cells'][name]['summary_sha256']!=expected:raise RuntimeError('Duplicate repetition with different contents')
        data['cells'][name]={'summary_sha256':expected,'summary':json.loads(p.read_text()),'source_path':str(p)}
    path.write_text(json.dumps(data,indent=2));print(json.dumps({'preserved_scaling_repetitions':len(data['cells']),'remaining':72-len(data['cells'])}),flush=True)
    subprocess.run([sys.executable,str(BASE/'work/continue_compact_evidence.py')],cwd=BASE,check=True)
if __name__=='__main__':main()
