"""Execute the authorized v9 campaign and continuously analyze its real results.

This local orchestration/reporting file does not alter the experiment package.
Authentication is inherited in memory from authenticated_modal.py.
"""
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9'
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
MIRROR = OUT / 'live_raw/project'
sys.path.insert(0, str(PROJECT))
import modal
import modal_agentroute as launcher
from modal_runner.plan import make_plan, unpack

PACKAGE = unpack('1.7b')
sys.path.insert(0, str(PACKAGE))
from agentroute.jobs import select_rows

METHODS = ['cascade', 'single', 'broadcast', 'no_comm', 'safesieve', 'card', 'selforg', 'agentnet']
NAMES = {'cascade': 'AgentRoute v9', 'single': 'Single', 'broadcast': 'Broadcast',
         'no_comm': 'No communication', 'safesieve': 'SafeSieve', 'card': 'CARD',
         'selforg': 'SelfOrg', 'agentnet': 'AgentNet'}
ROWS = select_rows(PACKAGE / 'data', 'mmlu', 'dev', 50)
GOLD = {r['id']: r['answers'][0] for r in ROWS}
STATE = {'controller_pid': os.getpid(), 'model': 'Qwen/Qwen3-1.7B',
         'campaign': 'v9-local', 'status': 'waiting_for_smoke', 'stages': {}}
LOCK = threading.RLock()
ANALYZED_COUNTS = None


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def event(kind, **data):
    with LOCK:
        item = {'utc': now(), 'kind': kind, **data}
        with (OUT / 'events.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(json.dumps(item, ensure_ascii=False), flush=True)


def persist():
    with LOCK:
        save(OUT / 'pipeline_state.json', dict(STATE, updated_utc=now()))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def download_new(volume, entries):
    paths = [e.path.lstrip('/') for e in entries if e.path.endswith('.json')
             and e.path.startswith('project/results/')]
    paths = [p for p in paths if not (OUT / 'live_raw' / p).exists()]

    def fetch(path):
        data = b''.join(volume.read_file(path))
        json.loads(data)  # Do not publish incomplete JSON from a live filesystem.
        dest = OUT / 'live_raw' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(fetch, paths):
            pass


def rows_by_method():
    result = {m: [] for m in METHODS}
    seen = set()
    for path in (MIRROR / 'results').glob('*/job.json'):
        job = read_json(path)
        if job['split'] != 'dev' or job['seed'] != 17 or job['ids'] != [r['id'] for r in ROWS]:
            raise RuntimeError('Live job differs from the recorded 50-question protocol')
        for row_path in path.parent.glob('*.json'):
            if row_path.name == 'job.json':
                continue
            row = read_json(row_path)
            cell = (row['method'], row['id'], row['seed'])
            if cell in seen:
                raise RuntimeError('Duplicate experiment cell')
            seen.add(cell)
            if row['method'] != job['method'] or row['id'] not in GOLD or row['seed'] != 17:
                raise RuntimeError('Attempt does not match its job')
            result[row['method']].append(row)
    return result


def answer_diagnostics(rows):
    counts = {'questions': 0, 'initial_any_correct': 0, 'latest_any_correct': 0,
              'final_correct': 0, 'initial_unanimity_stops': 0, 'unanimous_wrong': 0,
              'correct_lost_in_revision': 0, 'correct_gained_in_revision': 0,
              'correct_available_but_not_selected': 0, 'ties': 0,
              'invalid_revision_fallbacks': 0, 'paid_router_calls': 0,
              'paid_aggregation_calls': 0, 'initial_invalid_answers': 0,
              'latest_invalid_answers': 0, 'abstentions': 0}
    cases = []
    for row in rows:
        d = row.get('local_decision')
        if not d:
            continue
        gold = GOLD[row['id']]
        first = gold in d['initial_answers']
        last = gold in d['latest_answers']
        available = gold in d['effective_votes']
        counts['questions'] += 1
        counts['initial_any_correct'] += first
        counts['latest_any_correct'] += last
        counts['final_correct'] += row['quality'] == 1
        early = d['stop_reason'] == 'initial_unanimity'
        counts['initial_unanimity_stops'] += early
        counts['unanimous_wrong'] += early and row['quality'] == 0
        counts['correct_lost_in_revision'] += first and not last
        counts['correct_gained_in_revision'] += last and not first
        counts['correct_available_but_not_selected'] += available and row['quality'] == 0
        counts['ties'] += len(d['tied_answers']) > 1
        counts['invalid_revision_fallbacks'] += d['invalid_revision_fallbacks']
        counts['initial_invalid_answers'] += sum(a is None for a in d['initial_answers'])
        counts['latest_invalid_answers'] += sum(a is None for a in d['latest_answers'])
        counts['abstentions'] += d['status'] == 'no_valid_vote'
        counts['paid_router_calls'] += sum(c['category'] == 'router' for c in row['calls'])
        counts['paid_aggregation_calls'] += sum(c['category'] == 'aggregate' for c in row['calls'])
        cases.append({'id': row['id'], 'gold_for_offline_audit_only': gold,
                      'initial_answers': d['initial_answers'], 'latest_answers': d['latest_answers'],
                      'effective_votes': d['effective_votes'], 'selected_answer': d['selected_answer'],
                      'quality': row['quality'], 'stop_reason': d['stop_reason']})
    save(OUT / 'v9_answer_diagnostics.json', {'counts': counts, 'cases': cases,
         'gold_use': 'Post-inference local analysis only; never fed to the experiment.'})
    return counts


def render_report(progress, force=False):
    global ANALYZED_COUNTS
    grouped = rows_by_method()
    counts = tuple(len(grouped[m]) for m in METHODS)
    completed = tuple(m for m in METHODS if len(grouped[m]) == 50)
    # Run the package's unchanged statistical analyzer as complete method pairs arrive.
    if force or (completed and completed != ANALYZED_COUNTS):
        subprocess.run([sys.executable, str(PACKAGE / 'scripts/analyze.py'),
                        '--results', str(MIRROR / 'results'),
                        '--output', str(OUT / 'statistical_analysis.json')], check=True)
        ANALYZED_COUNTS = completed
    analysis_path = OUT / 'statistical_analysis.json'
    analysis = read_json(analysis_path) if analysis_path.exists() else {'summaries': [], 'paired_comparisons': []}
    summaries = {s['method']: s for s in analysis['summaries'] if s.get('complete')}
    diagnostics = answer_diagnostics(grouped['cascade'])
    complete = all(c == 50 for c in counts)
    report = ['# V9 live experiment report', '', f'Updated (UTC): {now()}', '',
              f'Campaign: v9-local. Controller status: {STATE["status"]}.', '',
              'Qwen3-1.7B; 50 common MMLU development questions; seed 17; eight complete systems. '
              'No component ablations. The fixed question budget is not stopped or extended based on interim scores.', '',
              '**' + ('All 400 evaluation attempts are present.' if complete else 'INCOMPLETE: results are accumulating.') + '**', '',
              'Accuracy intervals are shown only for complete 50-question method runs. '
              'Early completed-question counts can be biased by question order. '
              'These are exploratory development results, not confirmation on untouched questions.', '',
              '| System | Attempts | Correct so far | Accuracy, nominal 95% CI | Mean total Qwen tokens | Errors / invalid final |',
              '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        rows = grouped[method]
        s = summaries.get(method)
        accuracy = 'pending'
        tokens = 'pending'
        if s:
            lo, hi = s['accuracy_ci95']
            accuracy = f'{100*s["accuracy"]:.1f}% [{100*lo:.1f}, {100*hi:.1f}]'
            if s.get('total_online_tokens') is not None:
                tokens = f'{s["total_online_tokens"]:,.1f}'
        report.append(f'| {NAMES[method]} | {len(rows)}/50 | {sum(r["quality"] for r in rows):g} | '
                      f'{accuracy} | {tokens} | {sum(r["status"] != "ok" for r in rows)} / '
                      f'{sum(not r["format_ok"] for r in rows)} |')
    report += ['', '## Paired comparisons', '',
               'Positive accuracy difference favors AgentRoute; positive token saving means AgentRoute used fewer tokens. '
               'Only complete, matching 50-question pairs are compared. Bootstrap: 10,000 paired question resamples, seed 97. '
               'Intervals are nominal per-comparison 95% intervals. Repeated peeking is not a sequential significance test.', '',
               '| Baseline | Accuracy difference (pp), CI | Token saving, CI | AgentRoute wins / losses | Holm p (all seven comparisons) |',
               '|---|---:|---:|---:|---:|']
    for c in analysis['paired_comparisons']:
        lo, hi = c['paired_95ci']
        saving = 'withheld: incomplete metering'
        if 'token_saving_percent' in c:
            tl, th = c['token_saving_percent_paired_ci95']
            saving = f'{c["token_saving_percent"]:+.1f}% [{tl:+.1f}, {th:+.1f}]'
        p = f'{c["holm_p"]:.4f}' if complete and len(analysis['paired_comparisons']) == 7 else 'pending full family'
        report.append(f'| {NAMES[c["baseline"]]} | {100*c["quality_delta_agentroute_minus_baseline"]:+.1f} '
                      f'[{100*lo:+.1f}, {100*hi:+.1f}] | {saving} | '
                      f'{c["agentroute_only_correct"]}/{c["baseline_only_correct"]} | {p} |')
    if not analysis['paired_comparisons']:
        report.append('| No complete pairs yet | pending | pending | pending | pending |')
    report += ['', 'Non-significance is not equivalence or evidence of preserved accuracy. '
               'Statistical estimates do not establish execution authenticity. Native-paper parity of the baseline adaptations is not established.', '',
               '## Answer and cost diagnostics', '',
               f'AgentRoute traced questions: {diagnostics["questions"]}. '
               f'Correct answer present initially: {diagnostics["initial_any_correct"]}; '
               f'present in latest reports: {diagnostics["latest_any_correct"]}; '
               f'final correct: {diagnostics["final_correct"]}.', '',
               f'Initial-unanimity stops: {diagnostics["initial_unanimity_stops"]}; '
               f'wrong unanimous answers: {diagnostics["unanimous_wrong"]}; '
               f'correct answer lost during revision: {diagnostics["correct_lost_in_revision"]}; '
               f'correct answer available in effective votes but not selected: {diagnostics["correct_available_but_not_selected"]}.', '',
               f'Paid AgentRoute router calls: {diagnostics["paid_router_calls"]}; '
               f'paid AgentRoute final aggregation calls: {diagnostics["paid_aggregation_calls"]}.', '',
               '## Baseline fitting progress', '', 'Training attempts are separate from the 400 evaluation attempts.']
    for method, value in progress.get('fitting', {}).items():
        report.append(f'- {NAMES[method]}: {value["train_attempts"]}/120 train attempts; '
                      f'{value["iterations"]}/30 iterations; checkpoint present: {value["checkpoint"]}.')
    report += ['', '## Evidence and scope', '',
               'Source/config/model hashes, fixed question IDs, raw response IDs, authoritative token ledgers, '
               'Modal session records and verified exports are retained. Failures remain in denominators. '
               'Inference token comparisons exclude fitting cost; fitting progress and exported training ledgers are separate. '
               'Shared-server latency and logical messages do not establish absence of a distributed network bottleneck.', '',
               'Machine-readable files: statistical_analysis.json, v9_answer_diagnostics.json, live_progress.json, '
               'EXPERIMENT_PROTOCOL.json, pipeline_state.json and runs/*/session.json.']
    (OUT / 'LIVE_RESULTS.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    return counts


def snapshot(force=False):
    with LOCK:
        volume = modal.Volume.from_name('agentroute-codex-1-7b-v9-local')
        progress = {'updated_utc': now(), 'fitting': {}}
        try:
            entries = list(volume.iterdir('project/checkpoints/Qwen3-1.7B/mmlu', recursive=True))
            for method in ['safesieve', 'card', 'agentnet']:
                names = [e.path.rsplit('/', 1)[-1] for e in entries if ('/' + method + '/') in e.path]
                progress['fitting'][method] = {
                    'train_attempts': sum(n.startswith('train_') and n.endswith('.json') for n in names),
                    'iterations': sum(n.startswith('iteration_') for n in names),
                    'checkpoint': any(n in ['checkpoint.pt', 'checkpoint.pkl'] for n in names)}
        except modal.exception.NotFoundError:
            pass
        try:
            entries = list(volume.iterdir('project/results', recursive=True))
            download_new(volume, entries)
        except modal.exception.NotFoundError:
            pass
        counts = render_report(progress, force=force)
        progress['development'] = dict(zip(METHODS, counts))
        save(OUT / 'live_progress.json', progress)
        return progress


def monitor(stop):
    previous = None
    while not stop.is_set():
        try:
            p = snapshot()
            signature = json.dumps({k: v for k, v in p.items() if k != 'updated_utc'}, sort_keys=True)
            if signature != previous:
                event('progress', **p)
                previous = signature
        except Exception as exc:
            event('monitor_error', error_type=type(exc).__name__, message=str(exc))
        stop.wait(45)


def import_export(path):
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read('EXPORT_MANIFEST.sha256.json'))
        for name, digest in manifest.items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError('Export manifest mismatch')
            if name.startswith('project/results/') and name.endswith('.json'):
                dest = (OUT / 'live_raw' / name).resolve()
                if not dest.is_relative_to((OUT / 'live_raw').resolve()):
                    raise RuntimeError('Unsafe export path')
                if dest.exists() and dest.read_bytes() != data:
                    raise RuntimeError('Previously mirrored immutable result changed')
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)


def stage(name, stage_name, **kwargs):
    plan = make_plan('1.7b', stage_name, campaign='v9-local', **kwargs)
    STATE['status'] = name
    STATE['stages'][name] = {'status': 'starting', 'plan': plan}
    persist()
    before = set((OUT / 'runs').glob('*/session.json'))
    error = None
    try:
        launcher.run_cloud(plan, OUT / 'runs')
    except Exception as exc:
        error = exc
    new = set((OUT / 'runs').glob('*/session.json')) - before
    if len(new) != 1:
        raise RuntimeError('Expected exactly one session for the launched stage')
    path = new.pop()
    record = read_json(path)
    if record.get('export_status') == 'pending_recovery':
        launcher.recover(path)
        record = read_json(path)
    STATE['stages'][name].update(session=str(path), status=record['status'],
                                experiment_status=record.get('experiment_status'),
                                export_status=record.get('export_status'))
    persist()
    if record.get('export_status') == 'verified':
        with LOCK:
            import_export(path.parent / 'AgentRoute_results.zip')
            snapshot(force=True)
    if error:
        raise error
    return path


def wait_for_smoke():
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        paths = list((OUT / 'runs').glob('*/session.json'))
        smoke = [(p, read_json(p)) for p in paths if read_json(p)['plan']['stage'] == 'smoke']
        if len(smoke) > 1:
            raise RuntimeError('Multiple smoke operations; explicit inspection required')
        if smoke:
            path, record = smoke[0]
            if record.get('experiment_status') == 'failed':
                raise RuntimeError('Smoke failed; inspect raw preserved attempts')
            if record.get('experiment_status') == 'passed' and record.get('export_status') == 'verified':
                if record.get('cleanup_errors'):
                    raise RuntimeError('Smoke cleanup needs inspection')
                with zipfile.ZipFile(path.parent / 'AgentRoute_results.zip') as z:
                    prefix = 'project/setup/smoke_results/' + record['plan']['operation_id'] + '/'
                    rows = [json.loads(z.read(n)) for n in z.namelist()
                            if n.startswith(prefix) and n.endswith('.json') and not n.endswith('/job.json')]
                if len(rows) != 2 or any(r['status'] != 'ok' or not r['format_ok'] for r in rows):
                    raise RuntimeError('Smoke execution/format gate failed')
                if any(not r.get('local_decision') or r['local_decision']['version'] != 'v9-local-vote'
                       or r['llm_calls'] not in [4, 8]
                       or any(c['category'] != 'worker' for c in r['calls']) for r in rows):
                    raise RuntimeError('Smoke did not execute the expected no-paid-routing v9 protocol')
                review = {'operation_id': record['plan']['operation_id'], 'attempts': 2,
                          'correct': sum(r['quality'] for r in rows),
                          'worker_calls': [r['llm_calls'] for r in rows], 'paid_router_calls': 0,
                          'paid_aggregator_calls': 0, 'excluded_from_comparison': True}
                save(OUT / 'smoke_review.json', review)
                STATE['stages']['smoke'] = {'status': 'verified', 'session': str(path)}
                persist()
                event('smoke_verified', **review)
                return
        time.sleep(10)
    raise TimeoutError('Smoke did not finish within its execution limit')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Exclusive guard against accidentally launching the same paid campaign twice.
    with (OUT / 'controller_started.json').open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'utc': now()}, f)
    save(OUT / 'EXPERIMENT_PROTOCOL.json', {
        'recorded_utc': now(), 'version': 'v9-local-vote', 'model': 'Qwen/Qwen3-1.7B',
        'package_sha256': make_plan('1.7b', 'compare')['package_sha256'],
        'launcher_sha256': launcher.launcher_sha(), 'campaign': 'v9-local',
        'ids': [r['id'] for r in ROWS], 'split': 'dev', 'seed': 17, 'questions': 50,
        'methods': METHODS, 'total_evaluation_attempts': 400, 'component_ablations': False,
        'stages': ['smoke', 'core_complete_systems_dev', 'fit_remaining_and_complete_comparison'],
        'resume_core_results': True, 'changes_to_scientific_package': False,
        'accuracy_interval': 'Wilson 95% per complete single-seed method',
        'paired_intervals': '10000 paired question bootstrap resamples, seed 97',
        'accuracy_test': 'Exact McNemar seed 17; Holm family of seven at complete comparison',
        'interim_interpretation': 'descriptive; no sequential significance or score-based stopping',
        'noninferiority': 'not claimed from this tuned development sample',
        'smoke_excluded': True, 'training_excluded_from_eval_denominators': True})
    persist()
    if launcher.doctor():
        raise RuntimeError('Modal account check failed')
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop,), daemon=True)
    thread.start()
    try:
        wait_for_smoke()
        stage('core_comparison', 'dev', methods=['cascade', 'single', 'broadcast', 'no_comm'],
              datasets=['mmlu'], limit=50, hours=2)
        stage('full_comparison', 'compare', limit=50, hours=4)
        STATE['status'] = 'complete'
        persist()
        snapshot(force=True)
        event('campaign_complete', report=str(OUT / 'LIVE_RESULTS.md'))
    except BaseException as exc:
        STATE['status'] = 'needs_attention'
        STATE['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        persist()
        try:
            snapshot(force=True)
        except Exception as analysis_error:
            event('final_snapshot_error', error_type=type(analysis_error).__name__)
        raise
    finally:
        stop.set()
        thread.join(timeout=10)


if __name__ == '__main__':
    main()
