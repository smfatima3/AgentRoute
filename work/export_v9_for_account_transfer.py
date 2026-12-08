"""Stop the recorded old run and obtain a verified transfer archive, without a GPU."""
import hashlib
import json
from pathlib import Path
import sys

import stop_v9_for_tomorrow  # confirms scoped termination before exporting
import run_v9_experiments as run

run.OUT.joinpath('account_transfer').mkdir(exist_ok=True)
run.launcher.run_cloud(run.make_plan('1.7b', 'export', campaign='v9-local', hours=.5),
                       run.OUT / 'account_transfer' / 'exports')
sessions = sorted((run.OUT / 'account_transfer' / 'exports').glob('*/session.json'))
session_path = sessions[-1]
session = run.read_json(session_path)
if session.get('export_status') != 'verified' or session.get('cleanup_errors'):
    raise RuntimeError('Transfer export or CPU cleanup is not verified')
archive = session_path.parent / 'AgentRoute_results.zip'
run.import_export(archive)
progress = run.snapshot(force=True)
run.save(run.OUT / 'account_transfer' / 'source_export.json', {
    'utc': run.now(), 'archive': str(archive), 'session': str(session_path),
    'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
    'progress': progress, 'old_compute_stopped': True,
    'destination_account_label': 'shahmuhammadali590',
})
print(json.dumps({'transfer_archive_verified': str(archive), 'progress': progress}), flush=True)
