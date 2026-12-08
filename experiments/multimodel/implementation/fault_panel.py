"""Live systems panel. Open-loop arrivals, per-agent inference and physical HTTP relay."""
import concurrent.futures as cf
import itertools,json,math,os,random,signal,statistics,subprocess,sys,threading,time,urllib.request
from pathlib import Path
from agentroute.evidence_policy import choose_answer,select_reports
from agentroute.answer_keys import answer_key
from private_quality import instance,save
OUT=Path('/evidence')
tls=threading.local()
def exchange(text):
    import requests
    if not hasattr(tls,'session'):tls.session=requests.Session()
    body=text.encode();start=time.monotonic()
    response=tls.session.post(os.environ['RELAY_URL'],data=body,headers={'Authorization':os.environ['RELAY_SECRET']},timeout=30)
    response.raise_for_status()
    if response.content!=body:raise ValueError('Relay integrity failure')
    return response.content.decode(),{'bytes_each_way':len(body),'rpc_s':time.monotonic()-start}
def infer(item):
    actor,prompt,seed=item
    marker=None
    if actor==1 and seed==1018 and SCENARIO in ('slow','unavailable_once'):
        started=time.monotonic()
        if SCENARIO=='slow':
            time.sleep(2)
        else:
            # Logical worker is unavailable on its first revision dispatch.
            # Retry the same request once after the prescribed backoff.
            try:raise ConnectionError('injected actor-unavailable before model dispatch')
            except ConnectionError:time.sleep(.25)
        marker={'scenario':SCENARIO,'elapsed_s':time.monotonic()-started,'failed_dispatches':int(SCENARIO=='unavailable_once')}
    result=run_inference(item)
    if marker:result['injected_event']=marker
    return result

def run_inference(item):
    sender,prompt,seed=item
    data=dict(model=os.environ['AR_MODEL'],messages=[dict(role='user',content=prompt)],temperature=.2,max_tokens=128,seed=seed,chat_template_kwargs={'enable_thinking':False})
    request=urllib.request.Request('http://127.0.0.1:8010/v1/chat/completions',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    start=time.monotonic()
    with urllib.request.urlopen(request,timeout=180) as res:r=json.load(res)
    return dict(sender=sender,text=r['choices'][0]['message']['content'],id=r['id'],tokens=r['usage'],start=start,finish=time.monotonic(),prompt=prompt)
def question(q,n,method,scheduled,idx):
    start=time.monotonic();facts,gold=instance(1000+q,n)
    prompts=['Return the table letter at the secret index. Quote your own evidence. End with FINAL: A, B, C or D on its own line. Your private record: '+f for f in facts]
    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        first=list(pool.map(infer,[(i,p,17+i) for i,p in enumerate(prompts)]))
        def route(i):
            peers=[r for r in first if r['sender']!=i];cpu=time.thread_time_ns()
            if SCENARIO=='middleware':
                import requests
                resp=requests.post('http://127.0.0.1:8011/route',json={'method':method,'own':first[i]['text'],'peers':[{'sender':r['sender'],'text':r['text']} for r in peers]},timeout=15)
                resp.raise_for_status();ids=resp.json()['senders'];chosen=[r for r in peers if r['sender'] in ids]
            elif method=='dense':chosen=peers
            elif method=='no_comm':chosen=[]
            elif method=='centralized':chosen=peers if i==0 else [first[0]]
            else:
                chosen=select_reports(first[i]['text'],peers,'mcq')[:3]
                if method=='random_matched':chosen=random.Random(f'{q}/{i}/{n}').sample(peers,len(chosen))
            cpu=time.thread_time_ns()-cpu
            delivered=[exchange(json.dumps({'sender':r['sender'],'recipient':i,'text':r['text']})) for r in chosen]
            prompt=prompts[i]+'\nYour first report: '+first[i]['text']+'\nPeer reports:\n'+'\n'.join(d[0] for d in delivered)
            return (i,prompt,1017+i),dict(recipient=i,cpu_ns=cpu,deliveries=[d[1] for d in delivered])
        routed=list(pool.map(route,range(n)));last=list(pool.map(infer,[r[0] for r in routed]))
    final,votes=choose_answer(first,last,'mcq')
    return dict(idx=idx,q=q,start=start,scheduled=scheduled,finish=time.monotonic(),correct=answer_key(final,'mcq')==gold,initial=first,latest=last,routes=[r[1] for r in routed],votes=votes)
