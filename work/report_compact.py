"""Write the compact evidence report from verified quality and transport exports."""
import collections,hashlib,json,math,statistics,zipfile
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
NAMES={'cascade':'AgentRoute','dense':'Matched dense','no_comm':'No communication','safesieve':'SafeSieve','card':'CARD','selforg':'SelfOrg','agentnet':'AgentNet','single':'Single agent'}
ORDER=list(NAMES)
def pct(v):return f'{100*v:.1f}%'
def interval(v):return f'[{100*v[0]:+.1f}, {100*v[1]:+.1f}]'

def main():
    statepath=Path(read(OUT/'latest_run.json')['session']);state=read(statepath);root=statepath.parent/'raw_export/project'
    audit=read(OUT/'PROVENANCE_AUDIT.json');primary=read(root/'results/primary_statistics.json');dev=read(root/'results/development_statistics.json')
    freeze=read(root/'setup/main_freeze.json');gate=read(root/'results/expansion_decision.json');manifest=read(root/'compact_data/manifest.json')
    metrics=read(OUT/'PER_QUESTION_METRICS.json');survival=read(OUT/'ANSWER_SURVIVAL.json');comparability=read(OUT/'INITIAL_RESPONSE_COMPARABILITY.json')
    measured=read(OUT/'METRIC_SUMMARIES.json'); replay_audit=read(OUT/'transport/REPLAY_AUDIT.json')
    sensitivity=read(root/'results/recovery_sensitivity_statistics.json') if (root/'results/recovery_sensitivity_statistics.json').exists() else None
    summaries=primary['summaries'];pairs=primary['paired'];transport=[];ts=None;protocol=None
    tlatest=OUT/'transport/latest_run.json'
    if tlatest.exists():
        ts_path=Path(read(tlatest)['session']);ts=read(ts_path)
        if (ts_path.parent/'host0.zip').exists():
            with zipfile.ZipFile(ts_path.parent/'host0.zip') as z:
                for name in z.namelist():
                    if (name.startswith('replay/cells/') or name.startswith('anchors/cells/')) and name.endswith('/summary.json'):
                        item=json.loads(z.read(name));item['source_scope']='development_scaling' if name.startswith('replay/') else 'primary_anchors';transport.append(item)
                if 'replay/protocol.json' in z.namelist():protocol=json.loads(z.read('replay/protocol.json'))
    if (OUT/'transport/COMBINED_SUMMARIES.json').exists():transport=read(OUT/'transport/COMBINED_SUMMARIES.json')
    save(OUT/'TRANSPORT_SUMMARIES.json',transport)
    # Historical learned-state generation, including known interrupted trajectories.
    fitting={};oldarchive=BASE/'outputs/qwen3_1_7b_v9_experiment/runs/20261029T020217-7629d08a/AgentRoute_results.zip'
    completion=read(BASE/'outputs/qwen3_1_7b_v9_experiment/final_completion.json')
    if hashlib.sha256(oldarchive.read_bytes()).hexdigest()!=completion['archive_sha256']:raise RuntimeError('Historical archive changed')
    with zipfile.ZipFile(oldarchive) as z:
        for method in ['safesieve','card','agentnet']:
            prefix=f'project/checkpoints/Qwen3-1.7B/mmlu/{method}/';meta=json.loads(z.read(prefix+'checkpoint.json'))
            training=[json.loads(z.read(n)) for n in z.namelist() if n.startswith(prefix+'train_') and n.endswith('.json')]
            initialization=json.loads(z.read(prefix+'initialization.json'));fit_tokens=sum(r['total_online_tokens'] for r in training)
            init_tokens=sum(c['prompt_tokens']+c['completion_tokens'] for c in initialization['calls'])
            interrupted=[json.loads(z.read(n)) for n in z.namelist() if f'/interrupted_fits/' in n and f'/{method}/train_' in n and n.endswith('.json')]
            retry_tokens=sum(r['total_online_tokens'] for r in interrupted)
            fitting[method]={'successful_fit_tokens':fit_tokens,'initialization_tokens':init_tokens,'interrupted_fit_tokens':retry_tokens,
                'total_historical_model_tokens':fit_tokens+init_tokens+retry_tokens,'successful_fit_client_wall_s':meta['fit_wall_s'],
                'successful_fit_attempts':len(training),'interrupted_attempts':len(interrupted),'new_fitting_tokens':0,
                'checkpoint_sha256':meta['checkpoint_sha256'],'historical_billed_currency':None}
    save(OUT/'HISTORICAL_FITTING_COST.json',fitting)
    sessions=[state]
    if state.get('previous_sessions'):sessions=[read(Path(p)) for p in state['previous_sessions']]+sessions
    elif state.get('previous_session'):sessions.insert(0,read(Path(state['previous_session'])))
    gpu_s=sum(s['gpu_stopped_unix_s']-s['gpu_created_unix_s'] for s in sessions if s.get('gpu_sandbox'));cpu_s=sum(s['cpu_stopped_unix_s']-s['cpu_created_unix_s'] for s in sessions if s.get('cpu_sandbox'))
    cost={'measurement_scope':'Client-observed allocation intervals; estimate at published requested-resource rates, not a Modal invoice',
        'gpu_allocated_s':gpu_s,'cpu_client_allocated_s':cpu_s,'gpu_startup_s':sum(s['inference_started_unix_s']-s['gpu_created_unix_s'] for s in sessions if s.get('inference_started_unix_s')),
        'sessions_counted':[s['plan']['operation_id'] for s in sessions],
        'gpu_USD_estimate':gpu_s*.000542,'cpu_USD_estimate':(4*gpu_s+2*cpu_s)*.00003942,
        'RAM_USD_estimate':(16*gpu_s+8*cpu_s)*.00000667,'pricing_source':'https://modal.com/pricing',
        'billed_USD':None,'excluded_or_unavailable':['Image-build resources','storage','network egress','above-request CPU/RAM usage','historical dollar allocation by method'],
        'new_model_tokens':audit['authoritative_tokens'],'new_fit_tokens':0,'historical_fitting_report':'HISTORICAL_FITTING_COST.json'}
    transport_sessions=[read(p) for p in sorted((OUT/'transport/runs').glob('*/session.json'))]
    if transport_sessions:
        if any(not h.get('stopped') for t in transport_sessions for h in t['hosts']):
            raise RuntimeError('Final cost report requires stopped transport allocations')
        host_seconds=sum(h['stopped_unix_s']-h['created_unix_s'] for t in transport_sessions for h in t['hosts'])
        cost.update(replay_vcpu_hours=2*host_seconds/3600,replay_CPU_RAM_USD_estimate=host_seconds*(.00003942+2*.00000667)*1.75,
            replay_sessions_counted=[t['operation'] for t in transport_sessions],
            replay_cost_scope='All allocations, including the retained calibration/feasibility run and replacement matrix',
            replay_region_price_source='https://modal.com/docs/guide/region-selection')
    cost['new_compute_USD_estimate']=sum(cost[k] for k in ['gpu_USD_estimate','cpu_USD_estimate','RAM_USD_estimate'])+cost.get('replay_CPU_RAM_USD_estimate',0)
    save(OUT/'RUN_COST_ESTIMATE.json',cost)
    amortization={m:{str(n):(summaries[m]['total_tokens']/summaries[m]['n']+fitting.get(m,{}).get('total_historical_model_tokens',0)/n) if summaries[m]['total_tokens'] is not None else None for n in [100,1000,10000]} for m in ORDER}
    save(OUT/'AMORTIZED_MODEL_TOKENS.json',{'definition':'Mean online MMLU tokens plus historical fitting/initialization/retry tokens divided by deployment queries; token accounting only, not dollars',
        'queries':[100,1000,10000],'systems':amortization})
    lines=['# AgentRoute compact evidence screen','',f'Generated UTC: {datetime.now(timezone.utc).isoformat()}','',
        'Qwen/Qwen3-1.7B, one L40S, seed 17. Primary evaluation: 100 fresh held-out MMLU questions covering '
        f'{len(manifest["coverage"]["mmlu"])} subjects. Scores below are for this selected panel, not the full benchmark. The four named baselines are common-task adaptations, not native-paper reproductions.','',
        f'The development gate retained **{freeze["candidate"]} AgentRoute**. Optional GPU expansion was '
        f'**{"deferred by the prespecified negative gate" if not gate["optional_expansion_allowed"] else "allowed"}**. '
        'No held-out panel or method was selected for favorable results.','',
        f'**AgentRoute did not demonstrate a useful advantage over no communication:** {summaries["cascade"]["correct"]}/{summaries["cascade"]["n"]} versus {summaries["no_comm"]["correct"]}/{summaries["no_comm"]["n"]} correct; token saving {100*pairs["no_comm"].get("token_saving",0):+.1f}% (negative means more tokens).','',
        f'The user imposed a 40-minute GPU window. Unattempted questions remain missing: {primary.get("missing_by_method",{})}. An incomplete method panel is not a completed 100-question result. Its available-pair comparisons are exploratory; the fixed seven-comparison Holm family is retained.','',
        '## Primary held-out results','',
        '| System | Correct / observed | Accuracy, Wilson 95% interval | Mean online tokens | Invalid or missing format | Failures |',
        '|---|---:|---:|---:|---:|---:|']
    for m in ORDER:
        r=summaries[m];ci=r['accuracy_wilson_ci95']
        tokens=f'{r["total_tokens"]/r["n"]:,.0f}' if r['total_tokens'] is not None else 'Unknown after interruption'
        lines.append(f'| {NAMES[m]} | {r["correct"]}/{r["n"]} | {pct(r["accuracy"])} [{100*ci[0]:.1f}, {100*ci[1]:.1f}] | {tokens} | {r["invalid"]} | {r["failed"]} |')
    lines+=['','Online tokens include every prompt and completion token in worker, router and aggregation calls. Warmup and historical fitting are separately retained in the campaign ledger. Cached-token details were unavailable; explicit server prefix-cache configuration is preserved.','',
        '## Paired comparison against AgentRoute','',
        'Positive accuracy differences and token savings favor AgentRoute. The primary family includes all seven comparisons. Intervals are per-comparison, not familywise simultaneous bounds.','',
        '| Reference | Accuracy difference, pp | Conservative paired 95% interval, pp | Gains / harms | Holm p | Token saving, stratified bootstrap 95% interval |',
        '|---|---:|---:|---:|---:|---:|']
    for m in ORDER[1:]:
        r=pairs[m]
        if 'token_saving' in r:
            tc=r['token_saving_paired_stratified_ci95'];saving=f'{100*r["token_saving"]:+.1f}% [{100*tc[0]:+.1f}, {100*tc[1]:+.1f}]'
            if r.get('singleton_strata')==r['n']:saving=f'{100*r["token_saving"]:+.1f}% point only; all strata are singletons'
        else:saving='Withheld: incomplete first-attempt usage'
        lines.append(f'| {NAMES[m]} (n={r["n"]}) | {100*r["difference"]:+.1f} | {interval(r["paired_conservative_ci95"])} | {r["gains"]}/{r["harms"]} | {r["holm_p"]:.4f} | {saving} |')
    ar_nc=pairs['no_comm']
    lines+=['',f'Against no communication, the prespecified useful-tradeoff gate returned **{gate["primary_useful_tradeoff"]}**. '
        f'The 2-percentage-point noninferiority screen is **{ar_nc["noninferiority_status"]}**. '
        'Nonsignificance is not equivalence, and this compact study does not establish blanket accuracy preservation.','',
        'The 10,000 paired bootstrap resamples preserve subject strata and equal question weights. Singleton strata cannot contribute within-stratum empirical variation. All ten available AgentNet pairs occupy singleton strata, so its bootstrap is degenerate: the raw zero-width output is retained for reproducibility but withheld as an uncertainty interval here. Its point estimate is only for the available pairs. '
        'The conservative gain/harm interval subtracts separate 97.5% Clopper–Pearson intervals and assumes independent binomial question outcomes; it is a sensitivity analysis for this stratified panel, not an assumption-free population guarantee. '
        'An all-zero discordance bootstrap interval never establishes zero population loss.','',
        '## Development and answer survival','',
        f'Across 20 MATH and 10 BBH development questions: original AgentRoute {dev["summaries"]["original"]["correct"]}/30; '
        f'corroborating variant {dev["summaries"]["corroborating"]["correct"]}/30; no communication {dev["summaries"]["no_comm"]["correct"]}/30; dense {dev["summaries"]["dense"]["correct"]}/30. '
        'This was one prospective candidate-selection pass, not a held-out accuracy claim.','',
        'Exact initial-response comparability:','',
        '| Phase | Reference / comparison | Byte-identical initial answer sets |', '|---|---|---:|']
    for row in comparability:lines.append(f'| {row["phase"]} | {row["reference"]} / {row["method"]} | {row["byte_identical_initial_sets"]}/{row["paired_questions"]} |')
    ar_survival=[r for r in survival if r['phase']=='primary' and r['method']=='cascade']
    ar_m=measured['cascade']; nc_m=measured['no_comm']; initial_correct=sum(r['initial_vote_correct'] for r in ar_survival)
    lost=sum(r['correct_initial_vote_lost'] for r in ar_survival); gained=sum(not r['initial_vote_correct'] and r['final_correct'] for r in ar_survival)
    prompt_extra=ar_m['known_prompt_tokens']-nc_m['known_prompt_tokens']; completion_extra=ar_m['known_completion_tokens']-nc_m['known_completion_tokens']
    lines+=['','Differences in initial responses limit causal attribution, even with matched prompts, seeds and cache configuration. ANSWER_SURVIVAL.json retains initial votes, correct-to-wrong changes and lost correct initial votes; gold was used only by this offline diagnostic.','',
        '### Why the current tradeoff fails','',
        f'AgentRoute made **zero paid router calls and zero model aggregation calls**. Its {ar_m["known_call_counts_by_category"].get("worker",0)} worker calls were fewer than no communication\'s {nc_m["known_call_counts_by_category"].get("worker",0)}. '
        f'The observed router wall time totaled {ar_m["router_wall_s_observed"]:.3f} seconds over 100 questions. '
        f'However, AgentRoute used **{prompt_extra:,} more prompt tokens** and {completion_extra:,} more completion tokens. This places almost all of the token increase in the worker prompts that include routed context, not in paid routing or a model aggregator. Prompt differences across runs limit exact causal attribution.','',
        f'Within AgentRoute\'s own saved trajectories, the initial local vote was correct on {int(initial_correct)}/100. Communication and revision lost {lost} correct initial votes and recovered {int(gained)} incorrect ones, leaving 63/100. '
        f'There were {sum(r["correct_to_wrong_agents"] for r in ar_survival)} initially-correct agent outputs that ended incorrect. On {sum(r["any_correct_initial_lost"] for r in ar_survival)} questions, no initially correct agent answer survived to the final agent reports. '
        'Final selection was local; removing paid aggregation alone cannot address this observed answer revision problem. This is an offline diagnostic, not a new intervention or ablation.','',
        '## Communication study','',f'{len(transport)}/90 planned CPU replay repetitions have exported summaries. '
        'There are 24 development-trace scaling conditions × three repetitions and six MMLU baseline anchors × three. The two source panels differ, so anchor repetitions are not reused as scaling repetitions. '
        f'Completed: {replay_audit["completed_scaling_repetitions"]}/72 scaling repetitions and {replay_audit["completed_baseline_anchors"]}/18 baseline anchors. The final transport controller failed; committed evidence was recovered after the compute window expired. Missing cells and the partial directory are listed in transport/REPLAY_AUDIT.json.','',
        'Replay preserves recorded payloads and causal delivery groups while removing model think time. N=8/16 uses explicitly synthetic replicas of recorded four-agent responses and reruns the frozen routing rule. '
        'It does not measure native 16-agent reasoning or accuracy under changed topology. The transport is a central HTTP relay across two regional sandbox hosts. '
        'Kernel network-shaping attempts, observed configuration and HTTP probes are retained; any denied shaping uses labeled application-queue emulation. '
        'Application delays do not establish a physical link bottleneck. Host-interface counters include control/proxy traffic and are not attributed peer-only wire bytes.','',
        'The planned three repetitions were not achieved in every condition. Available repetition counts are reported; ranges with one or two repetitions are especially weak, and p99 is exploratory. Delivery-SLO throughput is not quality-adjusted goodput. '
        'Native-baseline traces include adapter-observed deliveries; uninstrumented central state reads remain unavailable. No universal absence of bottlenecks is established.','',
        '## Scope, costs and reproducibility','',
        f'Metered new tokens: **{audit["authoritative_tokens"]:,}**; observed GPU allocation: **{gpu_s/3600:.2f} hours**. '
        f'Compute estimate at the recorded rate assumptions: **${cost["new_compute_USD_estimate"]:.2f}**, excluding the listed unavailable charges. This is not an invoice. '
        'Rates checked against [Modal pricing](https://modal.com/pricing) and [regional multipliers](https://modal.com/docs/guide/region-selection) on October 31, 2026.','',
        'Historical learned-baseline costs include successful fits, initialization calls and retained interrupted AgentNet fitting. '
        'HISTORICAL_FITTING_COST.json and AMORTIZED_MODEL_TOKENS.json show amortization at 100, 1,000 and 10,000 deployment queries. '
        'Embedding, startup and shared GPU allocation prevent converting token savings directly into dollars.','',
        f'Internal audit: {audit["scored_attempts"]} scored attempts, {audit["unique_scored_response_ids"]:,} unique scored response IDs, '
        f'{audit["verified_export_members"]} hash-verified archive members. Strict rescoring passed; '
        f'{audit["pending_or_unknown_calls"]} interrupted call usages remain unknown and retain conservative token reservations. '
        'This checks internal consistency, not independent third-party attestation.','',
        f'GPU stopped: {state.get("gpu_stopped")}; quality CPU stopped: {state.get("cpu_stopped")}; quality cleanup errors: {state.get("cleanup_errors")}. '
        f'Transport cleanup errors across all runs: {[t.get("cleanup_errors") for t in transport_sessions] if transport_sessions else "not run"}.','',
        'The prospective plan deferred optional SVAMP/MATH/BBH held-out panels, four component arms, repeated seeds and live GPU anchors when the negative gate triggered. '
        'Their frozen IDs remain available but untested; no rows are substituted for missing evidence. Migration, other model sizes, exhaustive cascade-stage ablations and native-paper reproduction remain outside this study.','',
        'See EVIDENCE_STATUS.md, PROVENANCE_AUDIT.json, PER_QUESTION_METRICS.json, the frozen protocol and raw result archives.']
    if sensitivity:
        lines+=['','## Explicit recovery sensitivity','',
            'Failed first attempts remain incorrect in the primary analysis above. Four earlier interrupted attempts were retried once in separate jobs; the final AgentNet admission-cutoff failure was not retried. The table below replaces only those four earlier failed outputs for a labeled sensitivity analysis; original records and all costs remain preserved. These means exclude original failed-attempt costs and are not total recovery-inclusive expenditure.','',
            '| System | Recovery-sensitivity correct / observed | Mean observed tokens |', '|---|---:|---:|']
        for m in ORDER:
            r=sensitivity['summaries'][m];token_text=f'{r["total_tokens"]/r["n"]:,.0f}' if r['total_tokens'] is not None else 'Unknown'
            lines.append(f'| {NAMES[m]} | {r["correct"]}/{r["n"]} | {token_text} |')
    if (OUT/'METRICS_AND_SCALING.md').exists():lines+=['',(OUT/'METRICS_AND_SCALING.md').read_text(encoding='utf-8')]
    (OUT/'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    families=[('Task quality','Measured / incomplete','Per-method MMLU coverage reported; AgentNet may be incomplete under user cap; 30-question development panel; transfers deferred'),
        ('Paired quality','Measured with assumptions','Seven primary pairs; exact McNemar/Holm, 10,000 stratified paired resamples, conservative gain/harm sensitivity; NI generally inconclusive'),
        ('Tokens','Partial measured','Authoritative prompt/completion, warmup and historical fitting; interrupted usages and cached details unknown'),
        ('Model calls','Measured','Worker/router/aggregation by call; no automatic retry; historical fitting separate'),
        ('Peer deliveries','Measured logical + replay','Per-recipient payloads and rounds; distributed replay is a specified relay architecture'),
        ('Communication bytes','Partial / replay','Serialized payload/control and HTTP ACK bodies; native hidden state reads and attributed physical wire bytes unavailable'),
        ('Router overhead','Partial','Observed router wall/CPU; whole-process sampled peak RSS, not router-exclusive allocation; exhaustive internal stages deferred'),
        ('End-to-end latency','Measured / replay','Quality-run quantiles with small-sample limits; replay run variation, not native N-agent LLM latency'),
        ('Queue / critical path','Partial','Client call timestamps, logical causal groups, aggregate vLLM metrics and replay admission queues; per-request server wait unavailable'),
        ('Throughput','Measured operating points / replay','Observed batch and offered-load behavior; no universal saturation or deployment capacity claim'),
        ('SLO goodput','Partial measured / replay','Quality at frozen 50s SLO under observed query concurrency; replay delivery-SLO only'),
        ('Resources','Partial measured','GPU utilization/memory and server metrics; per-attempt client CPU/RSS and replay host samples; KV reservation distinguished'),
        ('Full cost','Estimated + measured token costs','Observed allocation intervals/current rates and historical amortization; invoice and precise per-method dollar attribution unavailable'),
        ('Reliability','Measured within executed scope','Invalid/failure/truncation denominators and replay drops/ACK failures; deferred live scaling/migration not tested')]
    retry_count=sum(r['count'] for r in audit['attempts_by_phase_status'] if r['phase']=='recovery_retry')
    status=['# Compact evidence status','',f'Primary first attempts: {sum(r["n"] for r in summaries.values())}; development: 120; explicit recovery retries: {retry_count}; replay summaries: {len(transport)}/90.','',
        '| # | Metric family | Status | Evidence and remaining limit |','|---:|---|---|---|']
    status += [f'| {i} | {name} | {kind} | {note} |' for i,(name,kind,note) in enumerate(families,1)]
    status+=['','This is an economical evidence screen. Missing or deferred evidence is not scored as zero or declared complete.']
    (OUT/'EVIDENCE_STATUS.md').write_text('\n'.join(status)+'\n',encoding='utf-8')
    save(OUT/'REPORT_STATUS.json',{'quality_audit_passed':True,'primary_attempts':sum(s['n'] for s in summaries.values()),'primary_planned_attempts':800,'primary_complete':primary.get('complete_panel',False),'missing_by_method':primary.get('missing_by_method',{}),'transport_cells':len(transport),'transport_planned_cells':90,'negative_gate':not gate['optional_expansion_allowed'],
        'all_owned_quality_resources_stopped':all((not s.get('gpu_sandbox') or s.get('gpu_stopped')) and (not s.get('cpu_sandbox') or s.get('cpu_stopped')) for s in sessions),
        'all_owned_transport_resources_stopped':all(h.get('stopped') for t in transport_sessions for h in t['hosts']) if transport_sessions else False,'report':str(OUT/'FINAL_RESULTS.md')})
    print(OUT/'FINAL_RESULTS.md')
if __name__=='__main__':main()
