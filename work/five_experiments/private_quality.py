"""Private-clue live study. Each model prompt has exactly one private observation."""
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from itertools import product

from agentroute.evidence_policy import choose_answer, select_reports
from agentroute.answer_keys import answer_key

MODEL_REVISION = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
METHODS = ['cascade', 'dense', 'no_comm', 'random_matched', 'no_dissent_filter', 'no_grouping', 'centralized']
SEEDS = [17, 29, 43]
ROOT = pathlib.Path('/evidence')


def instance(q, n):
    rng = random.Random(f'agentroute-private-table-v1/{q}/{n}')
    labels = list('ABCD')
    rng.shuffle(labels)
    x, y = rng.randrange(4), rng.randrange(4)
    facts = [f'The lookup index is {x}.', 'The table maps '+', '.join(f'{j} to {label}' for j,label in enumerate(labels))+'.']
    facts.extend(f'Unrelated record #{i} contains {rng.randrange(1000)}.' for i in range(n-2))
    rng.shuffle(facts)
    return facts, labels[x]


def generate(engine, tok, prompts, seed):
    from vllm import SamplingParams
    encoded = [tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for p in prompts]
    params = [SamplingParams(temperature=.2, max_tokens=128, seed=seed+i) for i in range(len(prompts))]
    started=time.monotonic()
    rows=engine.generate(encoded, params, use_tqdm=False)
    return [{'sender':i,'text':r.outputs[0].text,'prompt':prompts[i],'input_tokens':len(r.prompt_token_ids),'output_tokens':len(r.outputs[0].token_ids),'finish':r.outputs[0].finish_reason} for i,r in enumerate(rows)], time.monotonic()-started


def trial(engine,tok,q,n,seed,method):
    facts,gold=instance(q,n)
    intro='What letter does the lookup table return at the secret index? Each worker sees only its own record. Quote the useful contents of your record exactly, then end with FINAL: A, B, C or D on its own line. '
    public=[intro+'Your record: '+fact for fact in facts]
    initial,t1=generate(engine,tok,public,seed)
    peers=[];routes=[]
    for i in range(n):
        candidates=[r for r in initial if r['sender']!=i]
        start=time.process_time_ns()
        if method=='dense' or (method=='centralized' and i==0): selected=candidates
        elif method=='centralized': selected=[initial[0]]
        elif method=='no_comm': selected=[]
        else:
            selected=select_reports(initial[i]['text'],candidates,'mcq',method!='no_dissent_filter',method!='no_grouping')[:3]
            if method=='random_matched':
                selected=random.Random(f'{q}/{n}/{seed}/{i}').sample(candidates,len(selected))
        routes.append({'to':i,'senders':[r['sender'] for r in selected],'router_cpu_ns':time.process_time_ns()-start,'report_bytes':sum(len(r['text'].encode()) for r in selected)})
        peers.append(public[i]+'\nYour first report: '+initial[i]['text']+'\nIncoming reports:\n'+'\n'.join(r['text'] for r in selected))
    revised,t2=generate(engine,tok,peers,seed+1000)
    final,vote=choose_answer(initial,revised,'mcq')
    return dict(question=q,agents=n,seed=seed,method=method,gold=gold,initial=initial,revised=revised,routes=routes,vote=vote,correct=answer_key(final,'mcq')==gold,first_worker_correct=answer_key(revised[0]['text'],'mcq')==gold,round_s=[t1,t2])


def save(path,value):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(value));temp.replace(path)
    subprocess.run(['sync',str(ROOT)],check=True)


def main():
    import torch,vllm
    from vllm import LLM
    shard=int(sys.argv[1]); total=int(sys.argv[2])
    cases=list(product(range(48),SEEDS,METHODS))
    random.Random(817).shuffle(cases)
    plan=cases[shard::total]
    save(ROOT/'plan.json',dict(plan=plan,model_revision=MODEL_REVISION,source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),gpu=torch.cuda.get_device_name(),vllm=vllm.__version__,scope='private table lookup, four workers, two fixed rounds, no vote-summary broadcast, inference batched on one replica per shard; no physical transport timing',accuracy_margin=.02,question_unit=True))
    engine=LLM(model='/weights/model',max_model_len=4096,gpu_memory_utilization=.80,enforce_eager=True,enable_prefix_caching=False,dtype='bfloat16')
    tok=engine.get_tokenizer()
    for q,seed,method in plan:
        path=ROOT/f'{q}-{seed}-{method}.json'
        if path.exists():continue
        result=trial(engine,tok,q,4,seed,method)
        save(path,result)
    save(ROOT/'complete.json',{'attempts':len(plan)})


if __name__=='__main__':
    main()
