"""Reconnect the stopped v9 campaign without replacing immutable scientific code."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import run_v9_experiments as run

OUT = run.OUT
FAILED_OPERATION = '20261028T125923-a1386b00'
RECOVERY_SESSION = OUT / 'recovery_exports/20261028T172013-7fc21a19/session.json'

# Executed in the newly allocated CPU sandbox before GPU allocation. Both paths
# are explicitly within this campaign's project; the interrupted attempt is kept.
ARCHIVE_PARTIAL = r'''
from pathlib import Path
import hashlib,json
root=Path('/work/project').resolve()
source=root/'checkpoints/Qwen3-1.7B/mmlu/agentnet'
parent=root/'interrupted_fits/20261028T125923-a1386b00'
target=parent/'agentnet'
assert source.resolve().is_relative_to(root/'checkpoints')
assert target.resolve().is_relative_to(root/'interrupted_fits')
assert not source.is_symlink() and not parent.is_symlink()
if (source/'checkpoint.pkl').exists():
    print('Completed AgentNet checkpoint present; preserved without restart.',flush=True)
elif source.exists():
    if target.exists():raise RuntimeError('Archive destination already exists; refusing overwrite')
    records=list(source.glob('train_*.json'))
    if len(records)!=105:raise RuntimeError('Interrupted training count changed; inspect before moving')
    hashes={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.rglob('*') if p.is_file()}
    parent.mkdir(parents=True,exist_ok=True)
    source.rename(target)
    assert all(hashlib.sha256((target/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    (parent/'MANIFEST.sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    (parent/'INTERRUPTION.json').write_text(json.dumps({
        'operation_id':'20261028T125923-a1386b00','train_attempts':105,
        'complete_checkpoint':False,'disposition':'preserved; fresh AgentNet fit required',
        'reason':'Both sandboxes exited 137; diagnostics omit full resumable learner state.',
        'scientific_source_changed':False},indent=2)+'\n')
    print('Preserved and hash-verified 105 interrupted AgentNet training attempts.',flush=True)
elif target.exists():
    print('Interrupted AgentNet fit already preserved; active fit directory is absent.',flush=True)
else:
    raise RuntimeError('Expected interrupted AgentNet fit is absent')
'''


def main():
    recovery = run.read_json(RECOVERY_SESSION)
    if recovery.get('export_status') != 'verified' or recovery.get('cleanup_errors'):
        raise RuntimeError('Recovery export must be verified and its CPU cleaned up first')
    archive = RECOVERY_SESSION.parent / 'AgentRoute_results.zip'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != recovery['download']['sha256']:
        raise RuntimeError('Recovery archive hash mismatch')
    inspection = run.read_json(OUT / 'reconnection_inspection.json')
    if any(v.get('exit_code') != 137 for v in inspection['sandboxes'].values()):
        raise RuntimeError('Both old sandboxes must be confirmed terminated before reconnecting')
    with (OUT / 'reconnection_controller_started.json').open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'utc': run.now()}, f)

    prior = run.read_json(OUT / 'pipeline_state.json')
    run.save(OUT / 'pipeline_state_before_reconnection.json', prior)
    run.STATE = prior
    old_error = run.STATE.pop('error', None)
    run.STATE.setdefault('reconnections', []).append({
        'utc': run.now(), 'previous_controller_pid': prior['controller_pid'],
        'failed_operation': FAILED_OPERATION, 'previous_error': old_error,
        'recovery_export': str(archive), 'recovery_sha256': recovery['download']['sha256'],
        'preserved_evaluation_attempts': 200, 'preserved_fitted_checkpoints': ['card', 'safesieve'],
        'interrupted_agentnet_train_attempts': 105, 'agentnet_restart_required': True,
        'reason': 'Final checkpoint absent; diagnostic JSON does not contain full learner state',
        'new_execution_order': ['ready_baseline_evaluations', 'remaining_fit_and_comparison'],
        'scientific_source_changed': False})
    run.STATE.update(controller_pid=os.getpid(), status='reconnecting_ready_baselines')
    run.persist()
    note = '''# V9 reconnection

The earlier CPU and GPU sandboxes both exited with code 137 at approximately
2026-10-28 13:58 UTC. No specific cause is established by this exit code alone.

The recovery export is verified. All 200 completed development attempts and the
CARD and SafeSieve checkpoints are retained. The interrupted AgentNet fit contains
105 successful training records but no final checkpoint. Its JSON diagnostics omit
learner counters, full pool state and other state required by adapter.export();
they are not treated as an exact restart checkpoint.

The complete interrupted AgentNet directory is preserved under interrupted_fits
with a verified file manifest. Its cost remains part of the execution history.
Only AgentNet fitting restarts. No completed evaluation is rerun or discarded.

CARD, SafeSieve and SelfOrg are evaluated first, then the original complete-system
comparison resumes, fitting AgentNet and filling missing evaluation cells. Source,
model, settings, question IDs, seed and scorer remain unchanged. Only execution
order changes. Latency is descriptive across these execution phases.

The live report, paired statistics and offline consistency audit resume. The suite
remains a 50-question development comparison, with no component ablations.
'''
    (OUT / 'RECONNECTION.md').write_text(note, encoding='utf-8')

    original_remote = run.launcher.remote
    archived = False

    def remote_with_archive(sb, action, timeout):
        nonlocal archived
        original_remote(sb, action, timeout)
        if action == 'prepare' and not archived:
            p = sb.exec('python', '-c', ARCHIVE_PARTIAL, timeout=90,
                        stderr=run.modal.stream_type.StreamType.STDOUT)
            for line in p.stdout:
                print(line, end='', flush=True)
            if p.wait():
                raise RuntimeError('Interrupted fit preservation failed; GPU allocation must not proceed')
            archived = True

    run.launcher.remote = remote_with_archive
    original_render = run.render_report

    def report_with_recovery(progress, force=False):
        counts = original_render(progress, force)
        with (OUT / 'LIVE_RESULTS.md').open('a', encoding='utf-8') as f:
            f.write('\n## Reconnection history\n\n'
                    'The first full run stopped after 105 AgentNet training attempts. '
                    'The interrupted fit is preserved; only AgentNet fitting restarts. '
                    'CARD/SafeSieve checkpoints and all completed evaluations are reused. '
                    'Training counts above refer to the active fit; interrupted work is additional cost. '
                    'See RECONNECTION.md and the verified recovery export.\n')
        return counts

    run.render_report = report_with_recovery
    stop = threading.Event()
    thread = threading.Thread(target=run.monitor, args=(stop,), daemon=True)
    thread.start()
    reporter_log = (OUT / 'reporter_reconnected.log').open('a', encoding='utf-8')
    reporter = subprocess.Popen([sys.executable, str(run.ROOT / 'work/render_v9_progress.py'), '--watch'],
                                stdout=reporter_log, stderr=subprocess.STDOUT)
    run.STATE['reporter_pid'] = reporter.pid
    run.persist()
    try:
        if run.launcher.doctor():
            raise RuntimeError('Modal account check failed')
        run.stage('ready_baselines_reconnected', 'dev',
                  methods=['card', 'safesieve', 'selforg'], datasets=['mmlu'], limit=50, hours=2)
        run.stage('full_comparison_reconnected', 'compare', limit=50, hours=4)
        run.STATE['status'] = 'complete'
        run.persist()
        run.snapshot(force=True)
        run.event('reconnected_campaign_complete', report=str(OUT / 'LIVE_RESULTS.md'))
    except BaseException as exc:
        run.STATE['status'] = 'needs_attention'
        run.STATE['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        run.persist()
        try:
            run.snapshot(force=True)
        except Exception as analysis_error:
            run.event('reconnection_snapshot_error', error_type=type(analysis_error).__name__)
        raise
    finally:
        stop.set()
        thread.join(timeout=10)
        reporter_log.close()


if __name__ == '__main__':
    main()
