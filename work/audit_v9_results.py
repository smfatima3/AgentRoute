"""Offline consistency audit of real v9 rows; never supplies gold to inference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
PACKAGE = ROOT / 'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9/.prepared/agentroute_qwen3_1_7b_v9'
sys.path.insert(0, str(PACKAGE))
from agentroute.core import digest
from agentroute.evaluation import score_text
from agentroute.local_decision import choose_answer


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    protocol = read(OUT / 'EXPERIMENT_PROTOCOL.json')
    config = read(PACKAGE / 'configs/study.json')
    manifest = read(PACKAGE / 'data/manifest.json')
    data = {r['id']: r for r in map(json.loads, (PACKAGE / 'data/mmlu/dev.jsonl').read_text(encoding='utf-8').splitlines())}
    checks = Counter()
    failures = []
    ids = []
    file_hashes = {}
    methods = defaultdict(lambda: {'attempts': 0, 'correct': 0, 'calls': 0, 'tokens': 0,
                                   'format_errors': 0, 'inference_errors': 0,
                                   'calls_by_category': Counter(), 'tokens_by_category': Counter(),
                                   'worker_call_counts': Counter()})
    seen = set()

    def check(condition, label, context):
        checks[label] += 1
        if not condition:
            failures.append({'check': label, 'context': context})

    for job_path in sorted((OUT / 'live_raw/project/results').glob('*/job.json')):
        job = read(job_path)
        method = job['method']
        check(method in protocol['methods'], 'method_is_planned', method)
        check(job['ids'] == protocol['ids'] and job['seed'] == 17 and job['split'] == 'dev',
              'planned_ids_seed_split', method)
        check(job['model'] == protocol['model'] and job['model_revision'] == manifest['models'][job['model']],
              'model_revision', method)
        check(job['data_sha256'] == manifest['files']['mmlu/dev.jsonl'], 'data_hash', method)
        check(job['config_hash'] == digest(config), 'config_hash', method)
        for relative, expected in job['source_hashes'].items():
            actual = hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest()
            check(actual == expected, 'source_file_hash', method + '/' + relative)
        for path in sorted(job_path.parent.glob('*.json')):
            if path.name == 'job.json':
                continue
            row = read(path)
            context = method + '/' + row['id']
            cell = (method, row['id'], row['seed'])
            check(cell not in seen, 'unique_experiment_cell', context)
            seen.add(cell)
            check(row['id'] in protocol['ids'] and row['method'] == method and row['seed'] == 17,
                  'row_matches_job', context)
            expected = score_text(row.get('final_text', ''), data[row['id']])
            check(row['quality'] == expected['quality'], 'strict_score_recomputed', context)
            check(row['format_ok'] == expected['format_ok'], 'final_format_recomputed', context)
            check(row['llm_calls'] == len(row['calls']), 'call_count', context)
            metered = bool(row['calls']) and all(c.get('prompt_tokens') is not None and c.get('completion_tokens') is not None for c in row['calls'])
            check(row['usage_complete'] == metered, 'usage_completeness', context)
            tokens = sum(c['prompt_tokens'] + c['completion_tokens'] for c in row['calls']) if metered else None
            check(row['total_online_tokens'] == tokens, 'token_total_reconciled', context)
            check(len(row['raw_calls']) == len(row['calls']), 'raw_response_count', context)
            for call, raw in zip(row['calls'], row['raw_calls']):
                check(call.get('response_text') == raw['response'], 'raw_response_matches_ledger', context)
                check(bool(call.get('response_id')), 'response_id_present', context)
                if call.get('response_id'):
                    ids.append(call['response_id'])
                methods[method]['calls_by_category'][call['category']] += 1
                if call.get('prompt_tokens') is not None and call.get('completion_tokens') is not None:
                    methods[method]['tokens_by_category'][call['category']] += call['prompt_tokens'] + call['completion_tokens']
            if method == 'cascade':
                decision = row['local_decision']
                check(decision['version'] == 'v9-local-vote', 'v9_policy_version', context)
                check(all(c['category'] == 'worker' for c in row['calls']), 'no_paid_router_or_aggregator', context)
                check(len(row['calls']) == 4 * decision['worker_rounds'] and len(row['calls']) in (4, 8),
                      'four_or_eight_worker_calls', context)
                answer, recomputed = choose_answer(decision['initial_reports'], decision['latest_reports'])
                check(answer == row['final_text'], 'deterministic_selection_recomputed', context)
                check(all(recomputed[k] == decision[k] for k in recomputed), 'decision_trace_recomputed', context)
                methods[method]['worker_call_counts'][str(len(row['calls']))] += 1
            m = methods[method]
            m['attempts'] += 1
            m['correct'] += row['quality']
            m['calls'] += row['llm_calls']
            m['tokens'] += tokens or 0
            m['format_errors'] += not row['format_ok']
            m['inference_errors'] += row['status'] != 'ok'
            file_hashes[path.relative_to(OUT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    check(len(ids) == len(set(ids)), 'globally_unique_response_ids', 'all recorded evaluation calls')
    report = {'updated_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'v9 only; completed attempt files currently mirrored; smoke and fitting excluded',
              'status': 'passed' if not failures else 'failed', 'attempts': len(seen),
              'planned_attempts': 400, 'complete': len(seen) == 400,
              'response_ids': len(ids), 'unique_response_ids': len(set(ids)),
              'checks_performed': dict(checks), 'failures': failures, 'methods': dict(methods),
              'limitations': ['Consistency and provenance checks are not independent third-party attestation.',
                             'Scientific source is unchanged throughout the experiment; audit uses gold only offline.']}
    (OUT / 'v9_provenance_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (OUT / 'v9_raw_attempt_hashes.json').write_text(json.dumps(file_hashes, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ['methods', 'limitations']}, indent=2))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
