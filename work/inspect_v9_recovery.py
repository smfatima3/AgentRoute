import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import modal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
WRAPPER = ROOT / 'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9'
sys.path.insert(0, str(WRAPPER))
import modal_agentroute as launcher
from modal_runner.plan import make_plan

state = json.loads((OUT / 'runs/20261028T125923-a1386b00/session.json').read_text(encoding='utf-8'))
report = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'sandboxes': {}, 'agentnet_files': []}
for name in ['gpu_sandbox', 'cpu_sandbox']:
    try:
        report['sandboxes'][name] = {'id': state[name], 'exit_code': modal.Sandbox.from_id(state[name]).poll()}
    except Exception as exc:
        report['sandboxes'][name] = {'id': state[name], 'error_type': type(exc).__name__}
volume = modal.Volume.from_name(state['plan']['volume_name'])
for e in volume.iterdir('project/checkpoints/Qwen3-1.7B/mmlu/agentnet', recursive=True):
    report['agentnet_files'].append({'path': e.path, 'size': getattr(e, 'size', None)})
(OUT / 'reconnection_inspection.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'sandboxes': report['sandboxes'], 'agentnet_files': [e for e in report['agentnet_files'] if '/native_state/' in e['path'] or 'checkpoint' in e['path'].split('/')[-1]], 'file_count': len(report['agentnet_files'])}), flush=True)
if any(v.get('exit_code', 1) is None for v in report['sandboxes'].values()):
    raise RuntimeError('An original sandbox is still running; inspect before creating replacement compute')
plan = make_plan('1.7b', 'export', campaign='v9-local', hours=.5)
launcher.run_cloud(plan, OUT / 'recovery_exports')
