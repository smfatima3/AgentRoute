"""Read the final stopped run's persistent evidence. Never allocate compute."""
import json
from datetime import datetime, timezone
from pathlib import Path
import modal
from recover_compact_volumes import OUT, recover, read, save

def main():
    states = []
    paths = sorted((OUT/'runs').glob('*/session.json')) + sorted((OUT/'transport/runs').glob('*/session.json'))
    for path in paths:
        state = read(path)
        ids = [state[k] for k in ['gpu_sandbox', 'cpu_sandbox'] if state.get(k)]
        ids += [h['id'] for h in state.get('hosts', [])]
        for resource_id in ids:
            try:
                status = modal.Sandbox.from_id(resource_id).poll()
                states.append({'id': resource_id, 'exit_code': status, 'running': status is None, 'session': str(path)})
            except Exception as exc:
                states.append({'id': resource_id, 'error_type': type(exc).__name__, 'session': str(path)})
    result = {'checked_utc': datetime.now(timezone.utc).isoformat(), 'resources': states, 'new_compute_allocated': False}
    save(OUT/'FINAL_RESOURCE_CHECK.json', result)
    print(json.dumps(result), flush=True)
    if any(s.get('running') for s in states):
        raise RuntimeError('Owned resource is unexpectedly running; inspect exact ID before proceeding')
    state = read(Path(read(OUT/'transport/latest_run.json')['session']))
    exports = [recover('transport_162730_host'+str(i), modal.Volume.from_id(h['volume']), 'host') for i,h in enumerate(state['hosts'])]
    save(OUT/'transport/FINAL_RECOVERY_EXPORT.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'exports': exports, 'new_compute_allocated': False})
    print(json.dumps({'recovered': exports}), flush=True)

if __name__ == '__main__': main()
