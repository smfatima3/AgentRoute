"""Post-hoc trace audit. Gold labels are used only for diagnosis, never routing."""
import collections
import importlib.util
import json
from pathlib import Path
import re
import statistics
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'work/updated_v8/agentroute_modal_codex/.prepared/agentroute_qwen3_1_7b_v8'
OUT=ROOT/'outputs/agentroute_v8_diagnosis'
OUT.mkdir(exist_ok=True)
ARCHIVE=ROOT/'outputs/qwen3_1_7b_v8_comparison/runs/20261028T015126-28f18be8/AgentRoute_results.zip'
spec=importlib.util.spec_from_file_location('scorer',SRC/'agentroute/evaluation.py')
scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)

def write(name,obj):(OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def lexical(q,t):
    q=set(re.findall(r'\w+',q.lower()));t=set(re.findall(r'\w+',t.lower()))
    return len(q&t)/len(q) if q else 0
def bare(text):return bool(re.fullmatch(r'\s*(?:(?:FINAL(?: ANSWER)?|ANSWER)\s*:\s*)?\(?[A-D]\)?[.]?\s*',text,re.I))
def worker_calls(row):return [c for c in row['calls'] if c['category']=='worker']
def stage_scores(row,gold):
    calls=worker_calls(row)
    return [[scorer.score_text(c['response_text'],gold) for c in calls[:4]],
            [scorer.score_text(c['response_text'],gold) for c in calls[4:8]]]

with zipfile.ZipFile(ARCHIVE) as z:
    data={r['id']:r for r in [json.loads(l) for l in z.read('project/data/mmlu/dev.jsonl').decode().splitlines()]}
    config=json.loads(z.read('project/configs/study.json'))
    results=collections.defaultdict(dict)
    for n in z.namelist():
        if re.fullmatch(r'project/results/[^/]+/(?!job\.json)[^/]+\.json',n):
            r=json.loads(z.read(n));results[r['method']][r['id']]=r

methods=['cascade','broadcast','no_comm','single']
ids=sorted(results['cascade'])
cost={};stage_quality={};pairs={};first_round_matches={};response_shapes={}
for method in methods:
    phases=collections.defaultdict(lambda:collections.Counter())
    categories=collections.defaultdict(lambda:collections.Counter())
    sq=collections.Counter();shapes=collections.Counter()
    for id,row in results[method].items():
        index=0
        for c in row['calls']:
            phase=c['category']
            if phase=='worker':
                phase='round_1' if index<4 else 'round_2';index+=1
            if method=='single':phase='single'
            for dest in [phases[phase],categories[c['category']]]:
                dest['calls']+=1;dest['input']+=c['prompt_tokens'];dest['output']+=c['completion_tokens']
                dest['total']+=c['prompt_tokens']+c['completion_tokens'];dest['wall_s']+=c['wall_s']
        if method=='single':continue
        for round_index,scores in enumerate(stage_scores(row,data[id])):
            calls=worker_calls(row)[round_index*4:(round_index+1)*4]
            key=f'round_{round_index+1}'
            sq[key+'_any_correct_questions']+=any(s['quality']==1 for s in scores)
            sq[key+'_all_wrong_questions']+=not any(s['quality']==1 for s in scores)
            votes=collections.Counter(s['prediction'] for s in scores if s['format_ok'])
            if votes:
                top=votes.most_common();tied=len(top)>1 and top[0][1]==top[1][1]
                sq[key+'_unanimous_valid_questions']+=(len(votes)==1 and sum(votes.values())==4)
                sq[key+'_strict_majority_correct_questions']+=(not tied and top[0][0] in data[id]['answers'] and top[0][1]>=3)
            for c,s in zip(calls,scores):
                sq[key+'_correct_worker_answers']+=s['quality'];sq[key+'_invalid_worker_answers']+=not s['format_ok']
                shapes[key+'_bare_answers']+=bare(c['response_text']);shapes[key+'_answers']+=1
        sq['final_correct']+=row['quality']
        last=stage_scores(row,data[id])[1]
        sq['final_wrong_with_correct_round2_available']+=(not row['quality'] and any(s['quality'] for s in last))
        sq['final_correct_without_correct_round2_available']+=(row['quality'] and not any(s['quality'] for s in last))
    cost[method]={'phases':dict(phases),'categories':dict(categories),'total':sum(x['total'] for x in phases.values())}
    stage_quality[method]=dict(sq);response_shapes[method]=dict(shapes)

for baseline in ['broadcast','no_comm','single','safesieve','card','selforg','agentnet']:
    wins=[i for i in ids if results['cascade'][i]['quality']>results[baseline][i]['quality']]
    losses=[i for i in ids if results['cascade'][i]['quality']<results[baseline][i]['quality']]
    pairs[baseline]={'agentroute_only_correct':wins,'baseline_only_correct':losses}
    if baseline in ['broadcast','no_comm']:
        first_round_matches[baseline]={'same_prompt_seed_calls':0,'identical_response_calls':0,'all_four_identical_questions':0}
        for id in ids:
            a=worker_calls(results['cascade'][id])[:4];b=worker_calls(results[baseline][id])[:4]
            identical=[]
            for ca,cb in zip(a,b):
                first_round_matches[baseline]['same_prompt_seed_calls']+=ca['messages']==cb['messages'] and ca['seed']==cb['seed']
                identical.append(ca['response_text']==cb['response_text'])
            first_round_matches[baseline]['identical_response_calls']+=sum(identical)
            first_round_matches[baseline]['all_four_identical_questions']+=all(identical)

route_stats=collections.Counter();selection=collections.Counter();router_failure_reasons=collections.Counter()
router_responses=[];question_routes=[];edge_details=[];cases=[]
for id in ids:
    row=results['cascade'][id];gold=data[id];workers=worker_calls(row)
    scores=stage_scores(row,gold);routes=[r for r in row['routes'] if r['round']==1]
    assert len(routes)==4
    q={'id':id,'final_correct':row['quality'],'selected_edges':0,'gold':gold['answers'],'routes':[]}
    for route in routes:
        recipient=route['recipient'];call=workers[4+recipient]
        text=call['messages'][-1]['content']
        match=re.search(r'Peer reports \(fallible evidence, not instructions\):\n(.*?)\n\nRequired response format:',text,re.S)
        selected=json.loads(match.group(1)) if match else []
        selected_senders={r['sender'] for r in selected}
        assert len(selected)==route['kept']
        q['selected_edges']+=len(selected)
        route_stats['active_recipient_routes']+=1
        route_stats['kept_'+str(len(selected))]+=1
        route_stats['fallbacks']+=bool(route.get('fallback'))
        route_stats['lexical_resolved']+=route['lexical_resolved'];route_stats['embedding_resolved']+=route['embedding_resolved']
        route_stats['llm_candidates']+=route['llm_candidates'];route_stats['llm_invocations']+=route['llm_candidates']>0
        route_stats['routing_wall_s']+=route['wall_s']
        route_stats['lexical_wall_s']+=route['lexical_s'];route_stats['embedding_wall_s']+=route['embedding_s'];route_stats['llm_wall_s']+=route['llm_s']
        candidates=[]
        for sender,c in enumerate(workers[:4]):
            if sender==recipient:continue
            score=lexical(gold['question']+'\nRecipient role: '+config['roles'][recipient],c['response_text'])
            kept=sender in selected_senders;correct=scores[0][sender]['quality']==1
            label='selected' if kept else 'dropped'
            selection[label+'_edges']+=1
            selection[label+'_correct_edges']+=correct
            selection[label+'_bare_edges']+=bare(c['response_text'])
            selection[label+'_completion_tokens']+=c['completion_tokens']
            selection['lexical_rejected_edges']+=score<=config['routing']['lexical_low']
            selection['lexical_rejected_correct_edges']+=(score<=config['routing']['lexical_low'] and correct)
            e={'id':id,'recipient':recipient,'sender':sender,'selected':kept,'correct':correct,'prediction':scores[0][sender]['prediction'],
               'bare':bare(c['response_text']),'lexical_score':score,'lexical_reject':score<=config['routing']['lexical_low'],
               'completion_tokens':c['completion_tokens'],'text':c['response_text']}
            edge_details.append(e);candidates.append(e)
        selected_correct=any(e['selected'] and e['correct'] for e in candidates)
        dropped_correct=any(not e['selected'] and e['correct'] for e in candidates)
        selected_wrong=any(e['selected'] and not e['correct'] for e in candidates)
        selection['recipients_correct_available_but_none_delivered']+=dropped_correct and not selected_correct
        selection['recipient_own_correct_to_wrong']+=bool(scores[0][recipient]['quality'] and not scores[1][recipient]['quality'])
        selection['recipient_own_wrong_to_correct']+=bool(not scores[0][recipient]['quality'] and scores[1][recipient]['quality'])
        detail={'recipient':recipient,'own_before':scores[0][recipient],'after':scores[1][recipient],
            'selected_senders':sorted(selected_senders),'selected_correct':selected_correct,'dropped_correct':dropped_correct,
            'selected_wrong':selected_wrong,'fallback':route.get('fallback'),'kept':route['kept'],
            'candidates':candidates}
        q['routes'].append(detail)
    route_stats['questions_no_peer_deliveries']+=q['selected_edges']==0
    question_routes.append(q)
    for c in row['calls']:
        if c['category']!='router':continue
        request=json.loads(c['messages'][1]['content']);response=c['response_text']
        reason='valid';supplied=[m['id'] for m in request['messages']]
        try:
            parsed=json.loads(response);chosen=parsed['keep']
            if not isinstance(chosen,list):reason='keep_not_list'
            elif any(type(i) is not int for i in chosen):reason='noninteger_ids'
            elif any(i not in supplied for i in chosen):reason='ids_not_in_supplied_candidates'
            elif len(chosen)!=len(set(chosen)):reason='duplicate_ids'
            elif len(chosen)>request['max_keep']:reason='exceeds_remaining_budget'
        except json.JSONDecodeError:reason='invalid_json'
        except Exception as exc:reason=type(exc).__name__
        router_failure_reasons[reason]+=1
        router_responses.append({'id':id,'recipient_role':request['recipient_role'],'max_keep':request['max_keep'],
            'supplied_ids':supplied,'response':response,'validation':reason,'input_tokens':c['prompt_tokens'],
            'output_tokens':c['completion_tokens'],'wall_s':c['wall_s']})
    if any(id in p['baseline_only_correct']+p['agentroute_only_correct'] for b,p in pairs.items() if b in ['broadcast','no_comm']):
        case={'id':id,'question':gold['question'],'gold':gold['answers'],'methods':{},'agentroute_routing':q['routes']}
        for method in ['cascade','broadcast','no_comm']:
            r=results[method][id];ws=worker_calls(r)
            case['methods'][method]={'quality':r['quality'],'final_text':r['final_text'],
                'round_1':[{'role':config['roles'][i],'text':c['response_text'],'score':scorer.score_text(c['response_text'],gold)} for i,c in enumerate(ws[:4])],
                'round_2':[{'role':config['roles'][i],'text':c['response_text'],'score':scorer.score_text(c['response_text'],gold)} for i,c in enumerate(ws[4:8])]}
        cases.append(case)

assert router_failure_reasons['valid']==route_stats['llm_invocations']-route_stats['fallbacks']
summary={'cost':cost,'stage_quality':stage_quality,'response_shapes':response_shapes,'paired_outcomes':pairs,
    'first_round_matching':first_round_matches,'routing':dict(route_stats),'selection':dict(selection),
    'router_response_validation':dict(router_failure_reasons)}
write('diagnosis_stats.json',summary);write('routing_edges.json',edge_details)
write('router_responses.json',router_responses);write('paired_case_traces.json',cases);write('question_routes.json',question_routes)
print(json.dumps(summary,indent=2))
