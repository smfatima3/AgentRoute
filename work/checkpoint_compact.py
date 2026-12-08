"""Local, credential-free progress checkpoints that survive Codex turn limits."""
import argparse, hashlib, json, os, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / 'outputs/agentroute_compact_v11'
DEST = OUT / 'checkpoints'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def checkpoint():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder = DEST / stamp
    folder.mkdir(parents=True)
    candidates = [OUT / n for n in ['latest_run.json', 'recovery_run.json', 'EXECUTION_WINDOW.json',
        'PROVENANCE_AUDIT.json', 'REPORT_STATUS.json', 'RUN_COST_ESTIMATE.json', 'CHECKPOINT_GUIDE.md',
        'finish_run.json', 'GPU_TIMER.json', 'GPU_CUTOFF_CONFIRMATION.json', 'FINAL_RESOURCE_CHECK.json',
        'CURRENT_RESUME.md', 'EVIDENCE_README.md', 'FINAL_RESULTS.md', 'EVIDENCE_STATUS.md', 'STATISTICAL_REPRODUCTION.json',
        'ARCHIVE_VERIFICATION.json', 'FINAL_COMPLETION.json', 'EXECUTION_WINDOW_before_authorized_extension_20261030.json']]
    candidates += list((OUT / 'runs').glob('*/session.json'))
    candidates += list((OUT / 'runs').glob('*/recovery_inspection.json'))
    candidates += list((OUT / 'transport/runs').glob('*/session.json'))
    candidates += [OUT / 'transport' / n for n in ['latest_run.json', 'TIMING_REVISION.json',
        'calibration_reuse.json', 'anchor_preparation_error.json', 'REPLAY_AUDIT.json', 'FINAL_RECOVERY_EXPORT.json']]
    source = [BASE / 'work' / n for n in ['run_compact_recovery.py', 'run_compact_finish.py', 'run_compact_transport.py',
        'restart_compact_transport.py', 'continue_compact_evidence.py', 'recover_compact_volumes.py', 'audit_compact.py', 'report_compact.py', 'checkpoint_compact.py',
        'analyze_compact_metrics.py', 'plot_compact.py', 'package_compact.py', 'verify_compact_archive.py',
        'verify_compact_statistics.py', 'finalize_compact_replay.py', 'recover_compact_final_evidence.py']]
    source += list((BASE / 'work/compact_recovery').glob('*.py'))
    source += list((BASE / 'work/compact_transport').glob('*.py'))
    progress = None
    tails = {}
    for name in ['recovery_controller.log', 'transport_controller.log', 'transport_restart.log', 'finish_controller.log']:
        path = OUT / name
        if path.exists():
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
            tails[name] = lines[-15:]
            if name in ['recovery_controller.log','finish_controller.log']:
                for line in reversed(lines):
                    if line.startswith('{"progress_unix_s"'):
                        try: progress = json.loads(line)
                        except json.JSONDecodeError: pass
                        break
    states = {}
    for label, pointer in [('quality', OUT / 'latest_run.json'), ('finish', OUT/'finish_run.json'), ('transport', OUT / 'transport/latest_run.json')]:
        if pointer.exists():
            try:
                path = Path(read(pointer)['session'])
                states[label] = dict(path=str(path), state=read(path))
            except (OSError, json.JSONDecodeError) as exc:
                states[label] = {'read_error': type(exc).__name__}
    # The last periodic progress log can precede final drain/export; do not label
    # a finished run as active when its final ledger is available.
    final_pointer=OUT/'finish_run.json'
    if final_pointer.exists():
        final_state_path=Path(read(final_pointer)['session']);final_state=read(final_state_path)
        final_project=final_state_path.parent/'raw_export/project'
        final_budget=final_project/'results/expansion_decision.json'
        if final_state.get('gpu_stopped') and final_state.get('export_verified') and final_budget.exists():
            decision=read(final_budget);budget=decision['budget']
            progress={'progress_unix_s':decision['decision_unix_s'],'active':[],
                'source':'Verified final export budget; replaces stale periodic progress line',
                'attempts':budget['attempts_by_phase_status'],'tokens':budget['authoritative_tokens'],
                'reserved_total':budget['charged_tokens_including_outstanding'],
                'quality_outcome':final_state.get('quality_outcome')}
    snapshot = {'created_utc': datetime.now(timezone.utc).isoformat(), 'writer_pid': os.getpid(),
        'checkpoint_interval_s': 300, 'progress': progress, 'sessions': states,
        'log_tails': tails, 'guide': str(OUT / 'CHECKPOINT_GUIDE.md'),
        'scope': 'Local controller-state/source checkpoint. Remote per-question records persist atomically in Modal volumes; this is not a new full remote export.',
        'credentials': 'Excluded. Authenticate through hidden prompt only if a new Modal connection is needed.'}
    atomic(folder / 'progress.json', snapshot)
    entries = {}
    archive = folder / 'checkpoint.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in candidates + source:
            if not path.is_file(): continue
            raw = path.read_bytes()
            # Do not allow an accidentally added token literal into a checkpoint.
            import re
            if re.search(rb'\b(?:ak|as)-[A-Za-z0-9]{16,}', raw):
                raise RuntimeError('Credential-like literal detected; checkpoint file excluded by failing closed')
            name = path.relative_to(BASE).as_posix()
            z.writestr(name, raw)
            entries[name] = hashlib.sha256(raw).hexdigest()
        raw = (folder / 'progress.json').read_bytes()
        z.writestr('progress.json', raw)
        entries['progress.json'] = hashlib.sha256(raw).hexdigest()
        z.writestr('MANIFEST.sha256.json', json.dumps(entries, indent=2))
    with zipfile.ZipFile(archive) as z:
        for name, expected in entries.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise RuntimeError('Checkpoint verification failed')
    latest = {'created_utc': snapshot['created_utc'], 'checkpoint': str(folder),
        'archive': str(archive), 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'verified_members': len(entries), 'writer_pid': os.getpid(), 'progress': progress}
    atomic(DEST / 'LATEST.json', latest)
    print(json.dumps(latest), flush=True)
    return states

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    # Exclusive lock: a manual --once checkpoint is safe while one watcher is active.
    lock = DEST / 'writer.lock'
    fd = None
    if args.watch:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        atomic(DEST / 'writer.json', {'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(), 'interval_s': 300})
    try:
        window = read(OUT / 'EXECUTION_WINDOW.json')
        end = datetime.fromisoformat(window['hard_deadline_utc'].replace('Z', '+00:00')).timestamp() + 1800
        while True:
            checkpoint()
            if not args.watch or time.time() >= end: break
            if (OUT / 'REPORT_STATUS.json').exists():
                r = read(OUT / 'REPORT_STATUS.json')
                if r.get('all_owned_quality_resources_stopped') and r.get('all_owned_transport_resources_stopped') and (OUT / 'ARCHIVE_VERIFICATION.json').exists(): break
            time.sleep(min(300, max(1, end - time.time())))
    finally:
        if fd is not None:
            os.close(fd)
            lock.unlink(missing_ok=True)

if __name__ == '__main__': main()
