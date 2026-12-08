"""Offline measured operating points and repetition-level summaries, not capacity claims."""
import collections,json,re
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def quant(v):return np.quantile(v,[.5,.95,.99]).tolist() if v else None
def main():
    statepath=Path(read(OUT/'latest_run.json')['session']);state=read(statepath);root=statepath.parent/'raw_export/project'
    rows=[]
    for p in list((root/'results').glob('*/*.json'))+list((root/'recovery/v2/interrupted_first_attempts').glob('*.json')):
        r=read(p)
        if 'quality' in r and r.get('phase')=='primary':rows.append(r)
    result={}
    for method in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==method];success=[r for r in group if r['status']=='ok'];calls=[c for r in group for c in r.get('calls',[])];deliveries=[d for r in group for d in r.get('deliveries',[])]
        routes=[x for r in group for x in r.get('routes',[])];valid=[r for r in group if not r.get('latency_censored') and r.get('wall_s') is not None]
        active=sum(r['wall_s'] for r in valid);lat=[r['inference_wall_s'] for r in success];kinds={d['kind'] for d in deliveries}
        result[method]={'observed_first_attempts':len(group),'unattempted_of_100':100-len(group),'successful_outputs':len(success),
            'success_latency_p50_p95_p99_s':quant(lat),'latency_n':len(lat),'tail_status':'Exploratory small-sample quantiles conditional on success; report failure counts alongside',
            'known_call_counts_by_category':dict(collections.Counter(c['category'] for c in calls)),
            'known_prompt_tokens':sum(c.get('prompt_tokens') or 0 for c in calls),'known_completion_tokens':sum(c.get('completion_tokens') or 0 for c in calls),
            'unknown_call_usage':sum(c.get('prompt_tokens') is None or c.get('completion_tokens') is None for c in calls),
            'logical_deliveries_by_kind':dict(collections.Counter(d['kind'] for d in deliveries)),
            'logical_serialized_bytes_by_kind':{k:sum(d.get('serialized_bytes',d.get('payload_bytes',0)) for d in deliveries if d['kind']==k) for k in kinds},
            'logical_coverage':'Available final ledgers; missing interrupted/native hidden coordination is unavailable, not zero',
            'router_wall_s_observed':sum(x.get('wall_s') or 0 for x in routes) if any(x.get('wall_s') is not None for x in routes) else None,
            'router_cpu_s_observed':sum(x.get('cpu_s') or 0 for x in routes) if any(x.get('cpu_s') is not None for x in routes) else None,
            'embedding_wall_s_successes':sum(r.get('embedding_wall_s') or 0 for r in success),
            'model_call_wall_s_successes':sum(c.get('wall_s') or 0 for r in success for c in r['calls']),
            'successful_inference_wall_s':sum(lat),'client_cpu_s_observed':sum(r.get('client_cpu_s') or 0 for r in group),
            'client_peak_RSS_bytes':max([r['client_rss_peak_sampled_bytes'] for r in group if r.get('client_rss_peak_sampled_bytes') is not None],default=None),
            'active_attempt_time_s':active,'active_attempt_completed_qps':sum(r['status']=='ok' for r in valid)/active if active else None,
            'slo_s':50,'correct_on_time':sum(r['quality']==1 and r['inference_wall_s']<=50 for r in success),
            'active_attempt_correct_on_time_qps':sum(r['quality']==1 and r['status']=='ok' and r.get('inference_wall_s',float('inf'))<=50 for r in valid)/active if active else None,
            'throughput_scope':'Sum of sequential per-attempt client wall times; excludes startup, interruption gaps and unobserved/censored intervals. Shared model server at at most two active cells; not saturation capacity.',
            'inference_HTTP_request_body_bytes':sum(c.get('inference_http_request_body_bytes') or 0 for c in calls),
            'inference_HTTP_response_body_bytes':sum(c.get('inference_http_response_body_bytes') or 0 for c in calls),
            'inference_HTTP_byte_coverage':'Sum observed fields only; interrupted calls can have missing values',
            'actual_attributed_wire_bytes':None,'per_request_server_queue_wait_s':None,
            'truncated_model_calls':sum(c.get('finish_reason')=='length' for c in calls),'failed_attempts':sum(r['status']!='ok' for r in group),
            'invalid_completed_outputs':sum(not r.get('format_ok') for r in success),'censored_latency_attempts':sum(bool(r.get('latency_censored')) for r in group)}
    save(OUT/'METRIC_SUMMARIES.json',result)
    sessions=[statepath]+[Path(p) for p in state.get('previous_sessions',[])];resources=[]
    for path in sessions:
        s=read(path);file=path.parent/'resource_samples.jsonl'
        if not file.exists() or not s.get('gpu_created_unix_s'):continue
        samples=[];waiting=[];running=[];rss=[]
        for line in file.read_text(encoding='utf-8').splitlines():
            r=json.loads(line)
            if r.get('nvidia_smi_status')==0:
                fields=r['nvidia_smi_csv'].split(',')
                if len(fields)==7:samples.append([r['unix_s']]+[float(x) for x in fields[2:]])
            for key,dest in [('vllm:num_requests_waiting',waiting),('vllm:num_requests_running',running),('process_resident_memory_bytes',rss)]:
                match=re.search(r'^'+re.escape(key)+r'(?:\{[^\n]*\})?\s+([\d.eE+\-]+)',r.get('vllm_prometheus',''),re.M)
                if match:dest.append(float(match.group(1)))
        if samples:
            a=np.array(samples);duration=s['gpu_stopped_unix_s']-s['gpu_created_unix_s'];coverage=float(np.minimum(np.maximum(np.diff(a[:,0]),0),10).sum())
            resources.append({'operation':s['plan']['operation_id'],'samples':len(samples),'observed_span_s':float(a[-1,0]-a[0,0]),'allocation_s':duration,
                'covered_interval_s_capped_10s_per_gap':coverage,'allocation_coverage_fraction':coverage/duration,
                'sample_mean_GPU_util_percent':float(a[:,1].mean()),'sample_max_GPU_util_percent':float(a[:,1].max()),
                'sample_mean_memory_util_percent':float(a[:,2].mean()),'sample_max_GPU_memory_MiB':float(a[:,3].max()),
                'sample_mean_power_W':float(a[:,5].mean()),'server_waiting_sample_max':max(waiting,default=None),
                'server_running_sample_max':max(running,default=None),'server_process_peak_RSS_bytes':max(rss,default=None),
                'scope':'Sample means, not interpolated utilization or billed time. GPU memory includes weights and reservations; it is not occupied KV memory. Server process RSS excludes other processes.'})
    save(OUT/'RESOURCE_SUMMARIES.json',resources)
    transport=read(OUT/'transport/COMBINED_SUMMARIES.json');groups=collections.defaultdict(list)
    for r in transport:groups[(r['source_scope'],r['method'],r['agents'],r['mode'],r['offered_qps'])].append(r)
    aggregates=[]
    for key,items in sorted(groups.items()):
        row=dict(zip(['source_scope','method','agents','mode','offered_qps'],key));row.update(repetitions=len(items),scheduled_arrivals=sum(i['scheduled_arrivals'] for i in items),
            weak_tail_repetitions=sum(i['weak_tail_sample'] for i in items),failures=sum(i['failed_cohort'] for i in items),drops=sum(i['admission_drops'] for i in items))
        for field in ['completion_in_window_qps','delivery_slo_cohort_qps']:
            values=[i[field] for i in items];row[field]={'mean':float(np.mean(values)),'min':min(values),'max':max(values),'rep_values':values}
        values=[i['completed_cohort']/i['scheduled_arrivals'] for i in items];row['completion_fraction']={'mean':float(np.mean(values)),'min':min(values),'max':max(values),'rep_values':values}
        row['uncertainty']='Observed min/max across separate repetitions, not a confidence interval or iid request bootstrap';aggregates.append(row)
    save(OUT/'TRANSPORT_AGGREGATES.json',aggregates)
    from report_compact import NAMES,ORDER
    lines=['## Additional measured metrics','',
        'Successful-completion latency is conditional on success; all failures remain in the accuracy denominators. Active-attempt throughput excludes startup and interruption gaps and is not saturation capacity. Native hidden coordination and per-request server queue waits remain unavailable.','',
        '| System | Successful n | p50 / p95 latency, s | Mean embedding time, s | Correct within 50s | Worker / router / aggregate calls |',
        '|---|---:|---:|---:|---:|---:|']
    for m in ORDER:
        r=result[m];q=r['success_latency_p50_p95_p99_s'];lat=f'{q[0]:.2f} / {q[1]:.2f}' if q else 'Unavailable';c=r['known_call_counts_by_category']
        lines.append(f'| {NAMES[m]} | {r["successful_outputs"]} | {lat} | {r["embedding_wall_s_successes"]/max(1,r["successful_outputs"]):.2f} | {r["correct_on_time"]}/{r["observed_first_attempts"]} | {c.get("worker",0)} / {c.get("router",0)} / {c.get("aggregate",0)} |')
    lines+=['','AgentNet repeatedly encodes stored examples using BGE on CPU. Its measured embedding cost explains the long runtime; no caching or algorithm changes were introduced to improve its score. METRIC_SUMMARIES.json includes logical delivery kinds, serialized bytes, observed inference HTTP bodies, CPU/RSS, truncation and failure counts. RESOURCE_SUMMARIES.json includes GPU sampling coverage and observed utilization; allocated GPU memory is not occupied KV cache.','',
        '## Replay conditions and observed run variation','',
        'Ranges are minimum/maximum across separate repetitions, not confidence intervals. Replay measures delivery only, without model inference or quality-adjusted goodput.','',
        '| Scope | System | Agents | Network | Offered qps | Repeats | Completion fraction, mean [range] | Delivery-SLO qps, mean [range] |',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for r in aggregates:
        f=r['completion_fraction'];q=r['delivery_slo_cohort_qps']
        lines.append(f'| {r["source_scope"]} | {NAMES[r["method"]]} | {r["agents"]} | {r["mode"]} | {r["offered_qps"]:g} | {r["repetitions"]} | {f["mean"]:.3f} [{f["min"]:.3f}, {f["max"]:.3f}] | {q["mean"]:.3f} [{q["min"]:.3f}, {q["max"]:.3f}] |')
    anchor_path=OUT/'transport/anchor_trace_bundle.json'
    anchor=read(anchor_path) if anchor_path.exists() else None
    anchor_note=(f'Baseline anchor preparation used {anchor["source_question_count"]} common available source questions. Preparation is not an executed replay.' if anchor else 'Baseline transport anchors were not executed before the transport interruption and expired compute window.')
    lines+=['',anchor_note,'',
        'The 0.25-qps scheduler yields 14 steady arrivals per repeat through discrete rounding; actual counts are retained. Tail estimates at such counts are weak. Constrained runs use the recorded shaping mode; application-queue emulation does not establish a verified physical bottleneck. Synthetic scaling sets k=N−1, so its worst-case peer-delivery bound remains quadratic, R·N·(N−1), before central/control traffic and router work.','',
        '![Accuracy and token observations](plots/quality_and_tokens.png)','',
        '![Replay scaling and repetition ranges](plots/transport_scaling.png)']
    (OUT/'METRICS_AND_SCALING.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'methods':len(result),'resource_sessions':len(resources),'replay_conditions':len(aggregates)}))
if __name__=='__main__':main()
