"""Refresh a scientific figure and audit as v9's completed-system analysis changes."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/qwen3_1_7b_v9_experiment'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'work/matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['cascade', 'broadcast', 'no_comm', 'single', 'safesieve', 'card', 'selforg', 'agentnet']
NAMES = dict(zip(ORDER, ['AgentRoute v9', 'Broadcast', 'No communication', 'Single', 'SafeSieve', 'CARD', 'SelfOrg', 'AgentNet']))


def render():
    analysis = json.loads((OUT / 'statistical_analysis.json').read_text(encoding='utf-8'))
    records = {s['method']: s for s in analysis['summaries'] if s.get('complete')}
    methods = [m for m in ORDER if m in records]
    if not methods:
        return
    fig, (ax, cost) = plt.subplots(1, 2, figsize=(11.5, max(4.6, 1.65 + len(methods) * .58)),
                                 gridspec_kw={'width_ratios': [1.2, 1]}, layout='constrained')
    fig.set_facecolor('#fbfcfe')
    for axis in (ax, cost):
        axis.set_facecolor('#fbfcfe')
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.grid(axis='x', alpha=.16, zorder=0)
        axis.tick_params(axis='y', length=0)
    tokens = [records[m]['total_online_tokens'] for m in methods]
    for y, method in enumerate(methods):
        row = records[method]
        color = '#0c7c86' if method == 'cascade' else '#65758d'
        value = row['accuracy'] * 100
        low, high = [v * 100 for v in row['accuracy_ci95']]
        ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt='o', capsize=4,
                    color=color, markersize=7, linewidth=2, zorder=3)
        ax.text(99, y, f'{value:.0f}%', ha='right', va='center', color=color, weight='bold')
        if row['total_online_tokens'] is not None:
            cost.barh(y, row['total_online_tokens'], color=color, height=.48, zorder=2)
            cost.text(row['total_online_tokens'] + max(v or 0 for v in tokens)*.025, y,
                      f'{row["total_online_tokens"]:,.0f}', va='center', fontsize=10)
    ax.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    cost.set_yticks(range(len(methods)), [''] * len(methods))
    ax.set_xlim(0, 100)
    cost.set_xlim(0, max(v or 0 for v in tokens) * 1.23)
    for axis in (ax, cost):
        axis.set_ylim(len(methods)-.5, -.5)
    ax.set_title('Accuracy with nominal 95% Wilson intervals', loc='left', fontsize=11, pad=16)
    ax.set_xlabel('Correct answers (%)')
    cost.set_title('Mean total inference tokens per question', loc='left', fontsize=11, pad=16)
    cost.set_xlabel('Prompt + completion tokens across all calls')
    label = 'Complete' if len(methods) == 8 else f'Partial: {len(methods)} of 8 systems complete'
    fig.suptitle(f'Qwen3-1.7B · v9 development comparison\n{label}', fontsize=16, weight='bold', ha='left', x=.015)
    fig.supxlabel('50 common questions per shown system · seed 17 · training cost excluded\n'
                  'Tuned development sample; accuracy superiority and noninferiority are not established.',
                  fontsize=9, color='#475569')
    fig.savefig(OUT / 'v9_comparison.png', dpi=180)
    fig.savefig(OUT / 'v9_comparison.svg')
    plt.close(fig)
    return methods


def main():
    watching = '--watch' in sys.argv
    prior = None
    deadline = time.monotonic() + 7 * 3600
    while time.monotonic() < deadline:
        path = OUT / 'statistical_analysis.json'
        state_path = OUT / 'pipeline_state.json'
        state = json.loads(state_path.read_text(encoding='utf-8'))
        finished = state['status'] in ['complete', 'needs_attention']
        if path.exists() and (path.stat().st_mtime_ns != prior or finished):
            # State is written before the controller's final snapshot; allow it to settle.
            if finished:
                time.sleep(15)
            audit = subprocess.run([sys.executable, str(ROOT / 'work/audit_v9_results.py')],
                                   text=True, capture_output=True, encoding='utf-8')
            if audit.returncode:
                (OUT / 'audit_failure.log').write_text(audit.stdout + audit.stderr, encoding='utf-8')
                raise RuntimeError('v9 consistency audit failed; preserved diagnostic log')
            methods = render()
            marker = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                      'completed_systems': methods, 'audit': 'passed',
                      'experiment_status': state['status'], 'watcher_active': watching and not finished}
            (OUT / 'report_status.json').write_text(json.dumps(marker, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(marker), flush=True)
            prior = path.stat().st_mtime_ns
        if not watching or finished:
            return
        time.sleep(45)
    raise TimeoutError('Local report watcher reached its seven-hour limit; no cloud resources are controlled here')


if __name__ == '__main__':
    main()
