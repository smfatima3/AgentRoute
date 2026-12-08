"""Read only the recorded new-account run; never inspect credentials."""
import json
from pathlib import Path
import modal

root = Path(__file__).resolve().parents[1]
out = root / 'outputs/qwen3_1_7b_v9_experiment'
state = json.loads((out / 'runs/20261029T020217-7629d08a/session.json').read_text())
report = {'status': state['status'], 'operation_id': state['plan']['operation_id'], 'sandboxes': {}}
for kind in ['cpu_sandbox', 'gpu_sandbox']:
    if state.get(kind):
        sb = modal.Sandbox.from_id(state[kind])
        report['sandboxes'][kind] = {'id': state[kind], 'exit_code': sb.poll()}
        if kind == 'gpu_sandbox':
            p = sb.exec('tail', '-n', '12', '/gpu-logs/' + report['operation_id'] + '/server.log', timeout=20)
            report['server_log_tail'] = p.stdout.read()
            p.wait()
        else:
            p = sb.exec('tail', '-n', '5', '/work/project/logs/Qwen3-1.7B/fit/mmlu_agentnet_fit.log', timeout=20)
            report['agentnet_fit_log_tail'] = p.stdout.read()
            p.wait()
(out / 'account_transfer/live_diagnostics.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2), flush=True)
