"""Package existing evidence and verify every member; never allocate compute."""
import hashlib,io,json,re,zipfile
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent; OUT=BASE/'outputs/agentroute_compact_v11'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(raw):return hashlib.sha256(raw).hexdigest()
def scan(raw,name):
    if re.search(rb'\b(?:ak|as)-[A-Za-z0-9]{16,}',raw):raise RuntimeError('Credential-like literal in '+name)
def scan_zip(raw,name):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for item in z.infolist():
            if item.is_dir():continue
            value=z.read(item)
            if Path(item.filename).suffix.lower() in ['.json','.jsonl','.txt','.md','.py','.log','.toml','.yaml','.yml','.sh','.cfg','.ini','.ps1']:
                scan(value,name+'!'+item.filename)

def main():
    status=read(OUT/'REPORT_STATUS.json');audit=read(OUT/'PROVENANCE_AUDIT.json');stats=read(OUT/'STATISTICAL_REPRODUCTION.json');resources=read(OUT/'FINAL_RESOURCE_CHECK.json')
    assert status['quality_audit_passed'] and stats['status']=='passed'
    assert status['all_owned_quality_resources_stopped'] and status['all_owned_transport_resources_stopped']
    assert resources['resources'] and all(r.get('running') is False for r in resources['resources'])
    assert audit['known_token_and_call_count_reconciliation']=='passed'
    assert read(OUT/'PLOT_REVIEW.json')['visually_reviewed']
    sources=[]
    # Raw archives contain full source/data/ledgers; keep extracts out to avoid duplication.
    for p in OUT.iterdir():
        if p.is_file() and p.suffix in ['.md','.json','.log'] and p.name not in ['ARCHIVE_VERIFICATION.json','FINAL_COMPLETION.json']:sources.append(p)
    sources+=list((OUT/'plots').glob('*'))
    for parent in [OUT/'runs',OUT/'transport/runs']:
        for run in parent.iterdir():
            if run.is_dir():sources += [p for p in run.iterdir() if p.is_file()]
    sources += [p for p in (OUT/'transport').iterdir() if p.is_file()]
    sources += [p for p in (OUT/'salvage_20261030').iterdir() if p.is_file()]
    for name in ['audit_compact.py','analyze_compact_metrics.py','report_compact.py','plot_compact.py','package_compact.py','verify_compact_archive.py','verify_compact_statistics.py','finalize_compact_replay.py','checkpoint_compact.py','recover_compact_final_evidence.py','recover_compact_volumes.py','run_compact_finish.py','run_compact_transport.py','continue_compact_evidence.py','resume_compact_transport_final.py','gpu_timer_guard.py']:
        sources.append(BASE/'work'/name)
    for folder in ['compact_recovery','compact_transport']:
        sources += list((BASE/'work'/folder).glob('*.py'))
    sources += list((BASE/'work/compact_transport_versions').glob('*/*.py'))
    historical=BASE/'outputs/qwen3_1_7b_v9_experiment/runs/20261029T020217-7629d08a/AgentRoute_results.zip'
    sources += [historical,BASE/'outputs/qwen3_1_7b_v9_experiment/final_completion.json']
    sources += list((BASE/'outputs/agentroute_v10_evidence').glob('PILOT_RESULTS.md'))
    latest=read(OUT/'checkpoints/LATEST.json')
    sources += [OUT/'checkpoints/LATEST.json',Path(latest['archive']),Path(latest['checkpoint'])/'progress.json']
    # Preserve the real result/budget checkpoints of the final GPU session.
    final=Path(read(OUT/'latest_run.json')['session']).parent
    sources += [p for p in (final/'live_checkpoints').glob('*') if p.is_file()]
    sources=sorted(set(p.resolve() for p in sources if p.is_file()))
    dest=OUT/'AgentRoute_Compact_v11_Evidence.zip'; temp=dest.with_suffix('.building.zip')
    assert dest.resolve().is_relative_to(BASE.resolve()) and temp.resolve().is_relative_to(BASE.resolve())
    manifest={}
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sources:
            name=path.relative_to(BASE).as_posix(); raw=path.read_bytes()
            if path.suffix.lower()=='.zip':scan_zip(raw,name)
            else:scan(raw,name)
            z.writestr(name,raw,compress_type=zipfile.ZIP_STORED if path.suffix.lower()=='.zip' else zipfile.ZIP_DEFLATED)
            manifest[name]={'sha256':digest(raw),'bytes':len(raw)}
        z.writestr('MANIFEST.sha256.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temp) as z:
        assert len(z.namelist())==len(manifest)+1
        for name,item in manifest.items():
            raw=z.read(name)
            assert digest(raw)==item['sha256'] and len(raw)==item['bytes'],name
    temp.replace(dest)
    verification={'created_utc':datetime.now(timezone.utc).isoformat(),'archive':str(dest),'sha256':digest(dest.read_bytes()),'bytes':dest.stat().st_size,
        'verified_members':len(manifest),'all_members_verified':True,'credential_pattern_scan':'passed',
        'scope':'Verified archive of the capped, incomplete study. Packaging completion does not mean every planned experiment completed.'}
    (OUT/'ARCHIVE_VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
    (OUT/'AgentRoute_Compact_v11_Evidence.zip.sha256').write_text(verification['sha256']+'  '+dest.name+'\n')
    print(json.dumps(verification))
if __name__=='__main__':main()
