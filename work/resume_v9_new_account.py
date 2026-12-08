"""Transfer verified v9 evidence and resume unchanged science in the new Modal account."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile

import modal
import run_v9_experiments as run

TRANSFER = run.OUT / 'account_transfer'
LABEL = 'shahmuhammadali590'
VOLUME = 'agentroute-codex-1-7b-v9-local'

RESTORE = r'''
import hashlib,json,stat,zipfile
from pathlib import Path,PurePosixPath
root=Path('/work').resolve()
archive=root/'migration/source.zip'
record=json.loads((root/'migration/source.json').read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest()==record['sha256']
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('EXPORT_MANIFEST.sha256.json'))
    assert set(z.namelist())==set(manifest)|{'EXPORT_MANIFEST.sha256.json'}
    assert len(z.namelist())==len(set(z.namelist()))
    destinations=set()
    for name,digest in manifest.items():
        part=PurePosixPath(name)
        assert not part.is_absolute() and '..' not in part.parts
        assert not stat.S_ISLNK(z.getinfo(name).external_attr >> 16)
        assert part.parts[0] in ['project','deployment']
        relative=part if part.parts[0]=='project' else PurePosixPath(*part.parts[1:])
        target=(root/str(relative)).resolve()
        assert target.is_relative_to(root) and target!=root
        assert target not in destinations
        destinations.add(target)
        data=z.read(name)
        assert hashlib.sha256(data).hexdigest()==digest
        if target.exists():
            assert target.read_bytes()==data, f'Existing data differs: {relative}'
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
    for name,digest in manifest.items():
        relative=name if name.startswith('project/') else name.removeprefix('deployment/')
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest()==digest
receipt={'status':'verified','files':len(manifest),'archive_sha256':record['sha256'],
         'source_and_config_unchanged':True,'copied_existing_results':True}
(root/'migration/verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True)
'''


def transfer(source):
    archive = Path(source['archive'])
    if hashlib.sha256(archive.read_bytes()).hexdigest() != source['sha256']:
        raise RuntimeError('Source archive changed')
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('EXPORT_MANIFEST.sha256.json'))
        for name, digest in manifest.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise RuntimeError('Invalid archive member hash')
    volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
    volume.hydrate()
    entries = volume.listdir('/')
    existing = {e.path.lstrip('/') for e in entries}
    if existing:
        try:
            receipt = json.loads(b''.join(volume.read_file('migration/verified.json')))
        except modal.exception.NotFoundError:
            receipt = None
        except FileNotFoundError:
            receipt = None
        if receipt:
            if receipt['archive_sha256'] != source['sha256']:
                raise RuntimeError('Destination holds a different migration')
            run.event('existing_account_transfer_verified', files=receipt['files'])
            return
        previous = run.read_json(TRANSFER / 'destination_transfer.json')
        uploaded_source = json.loads(b''.join(volume.read_file('migration/source.json')))
        if (previous.get('volume_id') != volume.object_id or not previous.get('cpu_terminated')
                or uploaded_source['sha256'] != source['sha256']
                or hashlib.sha256(b''.join(volume.read_file('migration/source.zip'))).hexdigest() != source['sha256']):
            raise RuntimeError('Destination is not the verified interrupted transfer; refusing overwrite')
    else:
        with volume.batch_upload() as batch:
            batch.put_file(archive, '/migration/source.zip')
            batch.put_file(TRANSFER / 'source_export.json', '/migration/source.json')
    app = modal.App.lookup('agentroute-codex', create_if_missing=True)
    sb = None
    state = {'account_label': LABEL, 'volume_id': volume.object_id, 'volume_name': VOLUME,
             'utc': run.now(), 'status': 'restoring', 'archive_sha256': source['sha256']}
    try:
        with modal.enable_output():
            sb = modal.Sandbox.create('sleep', 'infinity', app=app,
                image=modal.Image.debian_slim(python_version='3.12'),
                cpu=1, memory=1024, timeout=900, volumes={'/work': volume})
            state['cpu_sandbox'] = sb.object_id
            run.save(TRANSFER / 'destination_transfer.json', state)
            process = sb.exec('python', '-c', RESTORE, timeout=600,
                stderr=modal.stream_type.StreamType.STDOUT)
            for line in process.stdout:
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError('Destination hash verification failed')
            state['status'] = 'verified'
    finally:
        if sb:
            sb.terminate(wait=True)
            state['cpu_terminated'] = True
        run.save(TRANSFER / 'destination_transfer.json', state)
    receipt = json.loads(b''.join(volume.read_file('migration/verified.json')))
    if receipt['archive_sha256'] != source['sha256']:
        raise RuntimeError('Committed transfer receipt differs')
    run.save(TRANSFER / 'destination_receipt.json', receipt)
    run.event('new_account_transfer_complete', **receipt)


def main():
    source = run.read_json(TRANSFER / 'source_export.json')
    if not source['old_compute_stopped']:
        raise RuntimeError('Old compute must be stopped')
    guard = TRANSFER / 'new_account_controller_started.json'
    if '--retry-transfer' in sys.argv:
        previous_state = run.read_json(run.OUT / 'pipeline_state.json')
        previous_transfer = run.read_json(TRANSFER / 'destination_transfer.json')
        if previous_state['status'] != 'needs_attention' or not previous_transfer.get('cpu_terminated'):
            raise RuntimeError('Prior controller and transfer must be stopped before retry')
        backup = guard.with_name('new_account_controller_first_transfer_attempt.json')
        if backup.exists():
            raise RuntimeError('Retry already attempted; inspect first')
        guard.rename(backup)
    with guard.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'utc': run.now(), 'account_label': LABEL}, f)
    prior = run.read_json(run.OUT / 'pipeline_state.json')
    run.save(TRANSFER / 'pipeline_state_before_switch.json', prior)
    run.STATE = prior
    run.STATE.pop('error', None)
    run.STATE.update(controller_pid=os.getpid(), status='transferring_to_new_account',
        account_label=LABEL, user_request='Resume training and comparison using the new account',
        automatic_restart=False)
    run.persist()
    stop = threading.Event()
    observer = None
    reporter = None
    reporter_log = None
    try:
        if run.launcher.doctor():
            raise RuntimeError('New Modal account authentication failed')
        transfer(source)
        run.STATE.setdefault('account_transfers', []).append({
            'utc': run.now(), 'account_label': LABEL, 'archive_sha256': source['sha256'],
            'scientific_package_changed': False, 'completed_evaluations_reused': True,
            'latency_interpretation': 'Descriptive; execution account and phase changed'})
        run.persist()
        observer = threading.Thread(target=run.monitor, args=(stop,), daemon=True)
        observer.start()
        reporter_log = (TRANSFER / 'reporter.log').open('a', encoding='utf-8')
        reporter = subprocess.Popen([sys.executable, str(run.ROOT / 'work/render_v9_progress.py'), '--watch'],
            stdout=reporter_log, stderr=subprocess.STDOUT)
        run.STATE['reporter_pid'] = reporter.pid
        run.persist()
        run.stage('full_comparison_new_account', 'compare', limit=50, hours=4)
        run.STATE['status'] = 'complete'
        run.persist()
        run.snapshot(force=True)
        subprocess.run([sys.executable, str(run.ROOT / 'work/audit_v9_results.py')], check=True)
        subprocess.run([sys.executable, str(run.ROOT / 'work/render_v9_progress.py')], check=True)
        run.event('new_account_campaign_complete', report=str(run.OUT / 'LIVE_RESULTS.md'))
    except BaseException as exc:
        run.STATE.update(status='needs_attention', error={'type': type(exc).__name__, 'message': str(exc)})
        run.persist()
        raise
    finally:
        stop.set()
        if observer:
            observer.join(timeout=10)
        if reporter and reporter.poll() is None:
            reporter.terminate()
            reporter.wait(timeout=30)
        if reporter_log:
            reporter_log.close()


if __name__ == '__main__':
    main()
