"""Package verified reports and raw exports without touching persistent cloud data."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/qwen3_1_7b_v8_comparison'
state=json.loads((OUT/'pipeline_state.json').read_text(encoding='utf-8'))
stats=json.loads((OUT/'verified_stats.json').read_text(encoding='utf-8'))
resources=json.loads((OUT/'resource_status.json').read_text(encoding='utf-8'))
assert all(r['exit_code'] is not None for r in resources.values())
assert stats['checks']['development_attempts']==400
files={}
for name in ['RESULTS.md','comparison.png','comparison.svg','verified_stats.json','per_question_metrics.json',
             'analysis.json','comparison_plan.json','comparison_health.json','smoke_review.json',
             'resource_status.json','pipeline_state.json','run_plans.json','live_training_diagnostics.json','generation_diagnostics.json']:
    files[name]=OUT/name
for name in ['launcher.log','compare_launcher.log','resource_monitor.log']:
    files['logs/'+name]=OUT/name
for stage in ['smoke','compare']:
    path=Path(state['stages'][stage]['session'])
    record=json.loads(path.read_text(encoding='utf-8'))
    assert record['export_status']=='verified' and not record.get('cleanup_errors')
    for p in path.parent.iterdir():
        if p.is_file():files['runs/'+stage+'/'+p.name]=p

manifest={}
pattern=re.compile(rb'\b(?:ak|as)-[A-Za-z0-9]{20,}\b')
for name,path in files.items():
    data=path.read_bytes()
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            for inner in z.namelist():assert not pattern.search(z.read(inner)),(name,inner)
    else:assert not pattern.search(data),name
    manifest[name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
bundle=ROOT/'outputs/AgentRoute_Qwen3_1.7B_v8_50Q_Comparison.zip'
with zipfile.ZipFile(bundle,'w') as z:
    for name,path in files.items():
        z.write(path,name,compress_type=zipfile.ZIP_STORED if path.suffix=='.zip' else zipfile.ZIP_DEFLATED)
    z.writestr('BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n',compress_type=zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
info={'path':str(bundle),'sha256':hashlib.sha256(bundle.read_bytes()).hexdigest(),'bytes':bundle.stat().st_size,'files':len(files)+1}
(OUT/'bundle.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,indent=2))
