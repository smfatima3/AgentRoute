"""Stop only the recorded active v9 sandboxes; preserve all persistent volumes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import modal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
SESSION = OUT / 'runs/20261028T172719-af35da1c/session.json'
state = json.loads(SESSION.read_text(encoding='utf-8'))
backup = SESSION.with_name('session_before_user_stop.json')
if not backup.exists():
    backup.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')


def stop(name):
    record = {'name': name, 'id': state[name], 'termination_confirmed': False, 'errors': []}
    for attempt in range(3):
        try:
            sandbox = modal.Sandbox.from_id(state[name])
            sandbox.terminate(wait=True)
            record['termination_confirmed'] = True
            try:
                record['exit_code'] = sandbox.poll()
            except Exception as exc:
                record['poll_error_type'] = type(exc).__name__
            print(json.dumps({'stopped': name, 'id': state[name], 'exit_code': record.get('exit_code')}), flush=True)
            return record
        except Exception as exc:
            record['errors'].append({'attempt': attempt + 1, 'type': type(exc).__name__})
            print(json.dumps({'retrying_stop': name, 'attempt': attempt + 1, 'error_type': type(exc).__name__}), flush=True)
            time.sleep(2)
    return record


with ThreadPoolExecutor(max_workers=2) as pool:
    results = list(pool.map(stop, ['gpu_sandbox', 'cpu_sandbox']))
confirmed = all(r['termination_confirmed'] for r in results)
report = {'utc': datetime.now(timezone.utc).isoformat(),
          'status': 'stopped_by_user' if confirmed else 'stop_needs_attention',
          'local_controllers_stopped': True, 'sandboxes': results,
          'persistent_volume': state['plan']['volume_name'], 'volumes_deleted': False,
          'automatic_restart': False, 'resume_requires_user_request': True}
(OUT / 'USER_STOP_CONFIRMED.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
state['status'] = report['status']
state['user_stop_utc'] = report['utc']
state['user_stop_details'] = results
SESSION.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
pipeline = json.loads((OUT / 'pipeline_state.json').read_text(encoding='utf-8'))
pipeline.update(status='paused_by_user' if confirmed else 'stop_needs_attention',
                updated_utc=report['utc'], automatic_restart=False,
                cloud_stop_confirmed=confirmed)
(OUT / 'pipeline_state.json').write_text(json.dumps(pipeline, indent=2) + '\n', encoding='utf-8')
(OUT / 'STOP_REQUESTED.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report), flush=True)
if not confirmed:
    raise SystemExit(2)
