"""Run remaining replay, wait without allocated CPU hosts, then finalize evidence."""
import hashlib,json,subprocess,sys,time,zipfile
from datetime import datetime
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11';TRANS=OUT/'transport'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def run(py,path,*args):subprocess.run([str(py),str(BASE/path),*map(str,args)],cwd=BASE,check=True)
def main():
    py=BASE/'work/v10_venv/Scripts/python.exe'
    run(sys.executable,'work/run_compact_transport.py','--scope','scaling')
    scaling_path=Path(read(TRANS/'latest_run.json')['session']);save(TRANS/'scaling_finish_run.json',{'session':str(scaling_path)})
    if any(not h.get('export_verified') for h in read(scaling_path)['hosts']):raise RuntimeError('Scaling export incomplete')
    hard=datetime.fromisoformat(read(OUT/'EXECUTION_WINDOW.json')['hard_deadline_utc'].replace('Z','+00:00')).timestamp()
    while time.time()<hard-900:
        latest=Path(read(OUT/'latest_run.json')['session']);state=read(latest)
        if state.get('status')=='failed':raise RuntimeError('Quality recovery failed; no new anchor hosts allocated')
        if state.get('status') in ['complete','budget_limited'] and state.get('export_verified'):break
        time.sleep(30)
    else:raise RuntimeError('Deadline reached while waiting for quality export')
    run(py,'work/audit_compact.py')
    run(py,'work/compact_transport/prepare.py','--project',latest.parent/'raw_export/project','--scope','primary_anchors','--common-available','--output',TRANS/'anchor_trace_bundle.json')
    run(sys.executable,'work/run_compact_transport.py','--scope','anchors')
    anchors_path=Path(read(TRANS/'latest_run.json')['session']);save(TRANS/'anchors_finish_run.json',{'session':str(anchors_path)})
    if any(not h.get('export_verified') for h in read(anchors_path)['hosts']):raise RuntimeError('Anchor export incomplete')
    combined={}
    preserved=read(TRANS/'completed_scaling_cells.json')
    for name,entry in preserved['cells'].items():
        item=entry['summary'];item['source_scope']='development_scaling';item['source_path']=entry['source_path'];combined[('development_scaling',name)]=item
    for scope,path in [('development_scaling',scaling_path),('primary_anchors',anchors_path)]:
        with zipfile.ZipFile(path.parent/'host0.zip') as z:
            if 'replay/complete.json' not in z.namelist():raise RuntimeError('Replay block lacks completion marker')
            for name in z.namelist():
                if name.startswith('replay/cells/') and name.endswith('/summary.json'):
                    key=(scope,Path(name).parent.name)
                    if key in combined:raise RuntimeError('Duplicate completed replay repetition')
                    item=json.loads(z.read(name));item.update(source_scope=scope,source_archive=str(path.parent/'host0.zip'),source_member=name);combined[key]=item
    if len(combined)!=90:raise RuntimeError('Replay matrix incomplete')
    save(TRANS/'COMBINED_SUMMARIES.json',list(combined.values()))
    # Scripts are local offline analysis. Wait for their explicit preparation marker.
    while not (OUT/'FINALIZER_READY.json').exists() and time.time()<hard:time.sleep(15)
    if not (OUT/'FINALIZER_READY.json').exists():raise RuntimeError('Offline finalizer not prepared')
    for script in ['work/analyze_compact_metrics.py','work/report_compact.py','work/plot_compact.py','work/package_compact.py']:
        run(py,script)
    run(py,'work/checkpoint_compact.py')
    save(OUT/'AUTOMATIC_COMPLETION.json',{'completed_utc':datetime.now().astimezone().isoformat(),'report':str(OUT/'FINAL_RESULTS.md')})
    print('Verified evidence archive and report completed.',flush=True)
if __name__=='__main__':main()
