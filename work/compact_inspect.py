"""Read-only snapshots from this campaign's known owned sandbox."""
import json
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
state=json.loads(Path(json.loads((OUT/'latest_run.json').read_text())['session']).read_text())
sb=modal.Sandbox.from_id(state['cpu_sandbox'])
files=['results/progress.json','setup/main_freeze.json','results/development_statistics.json','results/primary_statistics.json','results/expansion_decision.json']
for name in files:
    try:
        value=sb.filesystem.read_text('/work/project/'+name)
        dest=OUT/'live_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(value,encoding='utf-8')
        print('SAVED '+name)
    except Exception as exc:print(name+': '+type(exc).__name__)
for name in ['methods/selforg/selforg_main.py','README.md']:
    try:
        value=sb.filesystem.read_text('/work/project/upstream/selforg/'+name)
        dest=OUT/'upstream_inspection'/Path(name).name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(value,encoding='utf-8')
        print('SAVED upstream/selforg/'+name)
    except Exception as exc:print(name+': '+type(exc).__name__)
