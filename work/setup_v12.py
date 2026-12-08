"""Verify the adopted guide and create an isolated executor workspace."""
import hashlib,json,shutil,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent
GUIDE=BASE/'work/v12_guide/agentroute_v12_execution_guide'
DEST=BASE/'work/agentroute_v12'; OUT=BASE/'outputs/agentroute_v12_completion'
def main():
    manifest=json.loads((GUIDE/'FILES_SHA256.json').read_text())
    for name,expected in manifest.items():
        assert hashlib.sha256((GUIDE/name).read_bytes()).hexdigest()==expected,name
    DEST.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    for name in ['AGENTS.md','EXPERIMENT_GUIDE.md','campaign_spec.json','INPUT_EVIDENCE_STATUS.json']:
        target=DEST/name
        if target.exists():assert target.read_bytes()==(GUIDE/name).read_bytes()
        else:shutil.copyfile(GUIDE/name,target)
    for folder in ['tools','tests']:
        shutil.copytree(GUIDE/folder,DEST/folder,dirs_exist_ok=True)
    archive=BASE/'outputs/agentroute_compact_v11/AgentRoute_Compact_v11_Evidence.zip'
    expected='dae1e2d1f445b299bf717fdb40cc5a9321c99d57931557a9fb7dc48a683505bb'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    with zipfile.ZipFile(archive) as z:
        members=json.loads(z.read('MANIFEST.sha256.json'))
        for name,info in members.items():
            raw=z.read(name);assert len(raw)==info['bytes'] and hashlib.sha256(raw).hexdigest()==info['sha256'],name
    value={'guide_verified_members':len(manifest),'v11_archive_sha256':expected,'v11_verified_members':len(members),
           'legacy_scope':'Immutable prior evidence; generation, telemetry and physical-transport reuse assessed separately',
           'new_authorization':'User adopted v12 on 2026-10-31, requested concurrent sandboxes and 20-minute result exports on new account',
           'gpu_limit':2,'gpu_type':'L40S','status_interval_s':300,'result_export_interval_s':1200,'status':'PREPARING_NOT_COMPLETE'}
    (OUT/'SETUP_VERIFICATION.json').write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value))
if __name__=='__main__':main()
