"""Offline checks against actual archived records; no inference or cloud mutations."""
import collections,hashlib,json,re,sqlite3,sys,zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.resolve().read_bytes()).hexdigest()
def save(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def project_relative(remote):
    # Modal resolves volume mount symlinks to /__modal/volumes/<id>/project.
    match=re.fullmatch(r'(?:/work/project/|/__modal/volumes/[^/]+/project/)(.+)',remote)
    if not match or '..' in Path(match[1]).parts:raise RuntimeError('Unrecognized archived project path')
    return match[1]

def main():
    statepath=Path(read(OUT/'latest_run.json')['session']);state=read(statepath);archive=statepath.parent/'AgentRoute_results.zip'
    if not state.get('export_verified') or sha(archive)!=state['download']['sha256']:raise RuntimeError('Unverified export')
    dest=statepath.parent/'raw_export';dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('EXPORT_MANIFEST.sha256.json'))
        for name,expected in manifest.items():
            raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('Export member hash mismatch')
            path=(dest/name).resolve()
            canonical=Path(str(path).removeprefix('\\\\?\\'))
            canonical_dest=Path(str(dest.resolve()).removeprefix('\\\\?\\'))
            if not canonical.is_relative_to(canonical_dest):raise RuntimeError('Unsafe archive member')
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and path.read_bytes()!=raw:raise RuntimeError('Preserve changed local extraction')
            if not path.exists():path.write_bytes(raw)
    root=dest/'project';sys.path.insert(0,str(root))
    recovery_plan=root/'recovery/RECOVERY_PLAN.json'
    preserved_first_attempts=0
    if recovery_plan.exists():
        for remote,expected in read(recovery_plan)['first_attempt_hashes'].items():
            relative=project_relative(remote)
            if sha(root/relative)!=expected:raise RuntimeError('Original first attempt changed')
            preserved_first_attempts+=1
    second_plan=root/'recovery/v2/PLAN.json'
    if second_plan.exists():
        for remote,expected in read(second_plan)['preserved_hashes'].items():
            relative=project_relative(remote)
            if sha(root/relative)!=expected:raise RuntimeError('Second-recovery preserved evidence changed')
    from agentroute.evaluation import score_text,final_answer
    from agentroute.evidence_policy import choose_answer
    from agentroute.core import read_rows
    rows=[];calls=[];warmcalls=[];ids=[];sourcechecks=[]
    for jobpath in sorted((root/'results').glob('*/job.json')):
        job=read(jobpath)
        for relative,expected in job['source_hashes'].items():
            if sha(root/relative)!=expected:raise RuntimeError('Executed code hash mismatch')
        inputs={r['id']:r for r in read_rows(root/'compact_data'/job['dataset']/(job['split']+'.jsonl'))}
        for path in sorted(jobpath.parent.glob('*.json')):
            row=read(path)
            if 'quality' not in row or 'id' not in row:continue
            if row['id'] not in job['ids']:raise RuntimeError('Undeclared evaluated question')
            rescored=score_text(row.get('final_text',''),inputs[row['id']])
            if row['status']=='ok' and (rescored['quality']!=row['quality'] or rescored['format_ok']!=row['format_ok']):raise RuntimeError('Strict offline rescoring differs')
            if row.get('usage_complete'):
                total=sum(c['prompt_tokens']+c['completion_tokens'] for c in row['calls'])
                if total!=row['total_online_tokens']:raise RuntimeError('Token ledger mismatch')
            for call in row.get('calls',[]):
                if call.get('status')=='ok':
                    if not call.get('response_id'):raise RuntimeError('Missing successful response identity')
                    ids.append(call['response_id'])
            rows.append(row);calls.extend(row.get('calls',[]))
        warm=jobpath.parent/'warmup.json'
        if warm.exists():warmcalls.extend(read(warm)['calls'])
    for path in sorted((root/'recovery/v2/interrupted_first_attempts').glob('*.json')):
        row=read(path)
        if row['status']!='error' or row['quality']!=0:raise RuntimeError('Interrupted first attempt must remain a failure')
        rows.append(row);calls.extend(row.get('calls',[]))
        for call in row.get('calls',[]):
            if call.get('status')=='ok':ids.append(call['response_id'])
    if len(ids)!=len(set(ids)):raise RuntimeError('Duplicate scored response IDs')
    budget=root/'results/budget.sqlite'
    with sqlite3.connect(budget) as db:
        charged=db.execute('SELECT SUM(COALESCE(used,reserved)) FROM calls').fetchone()[0]
        actual=db.execute('SELECT SUM(used) FROM calls').fetchone()[0]
        ncalls=db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]
        pending=db.execute('SELECT COUNT(*) FROM calls WHERE used IS NULL').fetchone()[0]
        attempts=[dict(phase=p,status=s,count=n) for p,s,n in db.execute('SELECT phase,status,COUNT(*) FROM attempts GROUP BY phase,status')]
    allcalls=calls+warmcalls;reconciled=sum((c.get('prompt_tokens') or 0)+(c.get('completion_tokens') or 0) for c in allcalls)
    if actual!=reconciled:raise RuntimeError('Known authoritative tokens do not reconcile with attempt and warmup ledgers')
    if ncalls!=len(allcalls):raise RuntimeError('Campaign call-count reconciliation failed')
    audit={'archive_sha256':sha(archive),'verified_export_members':len(manifest),'scored_attempts':len(rows),
        'attempts_by_phase_status':attempts,'unique_scored_response_ids':len(set(ids)),
        'scored_calls':len(calls),'warmup_calls':len(warmcalls),'budget_calls':ncalls,
        'authoritative_tokens':actual,'charged_with_unknown_reservations':charged,'pending_or_unknown_calls':pending,
        'strict_rescoring':'passed','source_hashes':'passed','preserved_original_primary_attempts':preserved_first_attempts,
        'known_token_and_call_count_reconciliation':'passed','token_reconciliation':'passed' if pending==0 else 'known_usage_passed_with_explicit_unknown_calls',
        'interpretation':'Internal consistency and provenance audit; not independent third-party attestation',
        'gpu_stopped':state.get('gpu_stopped'),'cpu_stopped':state.get('cpu_stopped'),'cleanup_errors':state.get('cleanup_errors')}
    save(OUT/'PROVENANCE_AUDIT.json',audit)
    compact=[]
    for r in rows:
        compact.append({k:r.get(k) for k in ['attempt_id','id','phase','dataset','method','seed','quality','format_ok','status','stratum','inference_wall_s','wall_s','client_cpu_s','client_rss_peak_sampled_bytes','total_online_tokens','llm_calls','peer_messages','peer_payload_bytes','all_logical_deliveries','routing_wall_s']})
    save(OUT/'PER_QUESTION_METRICS.json',compact)
    # Offline answer-survival diagnostics, using gold only here.
    diagnostic=[];cache={}
    for r in rows:
        decision=r.get('local_decision')
        if not decision:continue
        inputs={x['id']:x for x in read_rows(root/'compact_data'/r['dataset']/(r['split']+'.jsonl'))};question=inputs[r['id']]
        def correct(text):
            key=(question['id'],final_answer(text))
            if key not in cache:cache[key]=score_text(text,question)['quality']
            return cache[key]
        initial=decision['initial_reports'];latest=decision['latest_reports'];before=[correct(v['text']) for v in initial];after=[correct(v['text']) for v in latest]
        initial_vote,_=choose_answer(initial,initial,question['metric'])
        diagnostic.append(dict(id=r['id'],dataset=r['dataset'],phase=r['phase'],method=r['method'],seed=r['seed'],
            initially_correct_agents=sum(before),finally_correct_agents=sum(after),
            correct_to_wrong_agents=sum(a==1 and b==0 for a,b in zip(before,after)),
            initial_vote_correct=correct(initial_vote),final_correct=r['quality'],
            correct_initial_vote_lost=correct(initial_vote)==1 and r['quality']==0,
            any_correct_initial_lost=any(before) and not any(after),stop_reason=decision['stop_reason'],
            initial_response_sha256=[hashlib.sha256(v['text'].encode()).hexdigest() for v in initial]))
    save(OUT/'ANSWER_SURVIVAL.json',diagnostic)
    bycell={(r['phase'],r['dataset'],r['method'],r['seed'],r['id']):r for r in diagnostic};comparability=[]
    for phase,methods in [('development',['original','corroborating','dense','no_comm']),('primary',['cascade','dense','no_comm'])]:
        reference=methods[0]
        for method in methods[1:]:
            shared=[]
            for key,value in bycell.items():
                ph,d,m,s,id=key;other=bycell.get((ph,d,method,s,id))
                if ph==phase and m==reference and other:shared.append(value['initial_response_sha256']==other['initial_response_sha256'])
            comparability.append(dict(phase=phase,reference=reference,method=method,paired_questions=len(shared),byte_identical_initial_sets=sum(shared)))
    save(OUT/'INITIAL_RESPONSE_COMPARABILITY.json',comparability)
    print(json.dumps({'audit':audit,'project':str(root),'answer_diagnostic_rows':len(diagnostic)},indent=2))
if __name__=='__main__':main()
