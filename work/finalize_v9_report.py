"""Summarize only the completed, audited campaign and its verified export."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
SESSION = OUT / 'runs/20261029T020217-7629d08a/session.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


session = read(SESSION)
analysis = read(OUT / 'statistical_analysis.json')
audit = read(OUT / 'v9_provenance_audit.json')
assert session['experiment_status'] == 'passed'
assert session['export_status'] == 'verified' and not session['cleanup_errors']
assert audit['status'] == 'passed' and audit['attempts'] == 400 and audit['complete']
rows = {r['method']: r for r in analysis['summaries']}
assert len(rows) == 8 and all(r['complete'] and r['attempted'] == 50 for r in rows.values())
pairs = {r['baseline']: r for r in analysis['paired_comparisons']}
assert len(pairs) == 7
archive = SESSION.parent / 'AgentRoute_results.zip'
archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
assert archive_hash == session['download']['sha256']
fitting = {}
with zipfile.ZipFile(archive) as z:
    manifest = json.loads(z.read('EXPORT_MANIFEST.sha256.json'))
    assert set(z.namelist()) == set(manifest) | {'EXPORT_MANIFEST.sha256.json'}
    for name, digest in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest() == digest
    for method in ['safesieve', 'card', 'agentnet']:
        prefix = f'project/checkpoints/Qwen3-1.7B/mmlu/{method}/'
        meta = json.loads(z.read(prefix + 'checkpoint.json'))
        checkpoint = prefix + ('checkpoint.pkl' if method == 'agentnet' else 'checkpoint.pt')
        assert hashlib.sha256(z.read(checkpoint)).hexdigest() == meta['checkpoint_sha256']
        attempts = [json.loads(z.read(n)) for n in z.namelist()
                    if n.startswith(prefix + 'train_') and n.endswith('.json')]
        assert len(attempts) == 120 and all(r['status'] == 'ok' for r in attempts)
        fitting[method] = {'training_attempts': 120, 'fit_wall_s': meta['fit_wall_s'],
                          'qwen_training_attempt_tokens': sum(r['total_online_tokens'] for r in attempts),
                          'checkpoint_sha256': meta['checkpoint_sha256']}
    old = 'project/interrupted_fits/20261028T125923-a1386b00/agentnet/train_'
    interrupted = [json.loads(z.read(n)) for n in z.namelist() if n.startswith(old) and n.endswith('.json')]
    interrupted_cost = sum(r['total_online_tokens'] for r in interrupted)

names = {'cascade': 'AgentRoute v9', 'single': 'Single', 'broadcast': 'Broadcast',
         'no_comm': 'No communication', 'safesieve': 'SafeSieve', 'card': 'CARD',
         'selforg': 'SelfOrg', 'agentnet': 'AgentNet'}
order = list(names)
report = ['# Completed v9 comparison', '',
          f'Finalized (UTC): {datetime.now(timezone.utc).isoformat()}', '',
          'All 400 evaluation attempts are present: Qwen3-1.7B on the same 50 MMLU development '
          'questions, seed 17, eight complete systems. All three fitted baselines completed '
          '120 training attempts and saved their final checkpoints. No component ablations were run.', '',
          'The launcher confirmed GPU and CPU termination with no cleanup errors. '
          'The export and every archived file passed SHA-256 verification. Persistent volumes are retained.', '',
          '| System | Correct | Accuracy (95% Wilson CI) | Mean inference tokens | Inference failures |',
          '|---|---:|---:|---:|---:|']
for method in order:
    r = rows[method]
    lo, hi = r['accuracy_ci95']
    report.append(f'| {names[method]} | {round(r["accuracy"]*50)}/50 | '
                  f'{100*r["accuracy"]:.0f}% [{100*lo:.1f}, {100*hi:.1f}] | '
                  f'{r["total_online_tokens"]:,.1f} | {r["failures"]} |')
report += ['', 'Tokens include prompt and completion usage across all model calls. '
           'Fitting and initialization costs are separate. Invalid answers remain in the denominator.', '',
           '## Paired statistics', '',
           'Positive accuracy differences and positive token savings favor AgentRoute. '
           'Intervals use 10,000 paired question bootstrap samples (seed 97); '
           'the accuracy test is exact McNemar with Holm correction across all seven comparisons.', '',
           '| Baseline | Accuracy difference, pp (95% CI) | Token saving (95% CI) | Wins/losses | Holm p |',
           '|---|---:|---:|---:|---:|']
for method in order[1:]:
    c = pairs[method]
    lo, hi = c['paired_95ci']
    tl, th = c['token_saving_percent_paired_ci95']
    report.append(f'| {names[method]} | {100*c["quality_delta_agentroute_minus_baseline"]:+.1f} '
                  f'[{100*lo:+.1f}, {100*hi:+.1f}] | {c["token_saving_percent"]:+.1f}% '
                  f'[{tl:+.1f}, {th:+.1f}] | {c["agentroute_only_correct"]}/{c["baseline_only_correct"]} '
                  f'| {c["holm_p"]:.4f} |')
report += ['', 'Intervals are nominal per-comparison 95% intervals, not simultaneous confidence bounds. '
           'This is an exploratory development sample. Non-significance does not establish equivalence '
           'or noninferiority. Baselines are documented adaptations; native-paper reproduction is not established. '
           'Logical message counts and shared-server latency do not demonstrate absence of a distributed network bottleneck.', '',
           '## Training cost retained separately', '',
           '| Baseline | Completed training attempts | Qwen tokens in training attempts | Recorded fit duration |',
           '|---|---:|---:|---:|']
for method, r in fitting.items():
    report.append(f'| {names[method]} | 120 | {r["qwen_training_attempt_tokens"]:,} | {r["fit_wall_s"]/60:.1f} min |')
report += ['', f'The interrupted earlier AgentNet fit is preserved separately: {len(interrupted)} '
           f'attempts and {interrupted_cost:,} Qwen tokens. These are additional execution costs, '
           'not additional independent evaluation questions. Training token totals above exclude '
           'initialization, embedding work, image builds and GPU startup. Actual Modal currency charges are not inferred.', '',
           '## Execution evidence', '',
           f'The offline audit passed for all {audit["attempts"]} attempts and '
           f'{audit["unique_response_ids"]:,} unique response IDs. Checks cover source/config/model/data '
           'hashes, question IDs, strict rescoring, response/ledger consistency and token reconciliation. '
           'These are internal consistency checks, not independent third-party attestation.', '',
           'AgentRoute used zero paid router calls and zero paid final aggregation calls. '
           'The account migration preserved the previous attempts byte-for-byte; the interrupted fit '
           'and account change are documented in RECONNECTION.md and ACCOUNT_TRANSFER.md.', '',
           f'Verified archive: `{archive.name}`; SHA-256 `{archive_hash}`.', '',
           'See LIVE_RESULTS.md, statistical_analysis.json, v9_provenance_audit.json, '
           'v9_answer_diagnostics.json and the recorded Modal sessions for full evidence.']
(OUT / 'FINAL_RESULTS.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
(OUT / 'final_completion.json').write_text(json.dumps({
    'utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete', 'attempts': 400,
    'session': str(SESSION), 'archive': str(archive), 'archive_sha256': archive_hash,
    'export_files_verified': len(manifest), 'gpu_cpu_termination_confirmed_by_launcher': True,
    'audit': 'passed', 'fitting': fitting,
    'interrupted_agentnet': {'attempts': len(interrupted), 'qwen_tokens': interrupted_cost},
}, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'report': str(OUT / 'FINAL_RESULTS.md'), 'export_files_verified': len(manifest),
                  'all_attempts': audit['attempts'], 'training': fitting}), flush=True)
