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
    data=dict(model='qwen',messages=[dict(role='user',content=prompt)],temperature=.2,max_tokens=128,seed=seed,chat_template_kwargs={'enable_thinking':False})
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
def main():
    global SCENARIO
    SCENARIO='normal'
    service=subprocess.Popen([sys.executable,'/study/route_service.py'])
    rep=int(sys.argv[2])
    cases=list(itertools.product([4],['dense','cascade'],['normal','burst','slow','unavailable_once','middleware']))
    random.Random(812+rep).shuffle(cases)
    save(OUT/'design.json',dict(cases=cases,rep=rep,mode=os.environ['LINK_MODE'],slo_s=10,window_s=64,max_inflight=8,scope='logical reasoning agents on one GPU replica, peer messages traverse measured two-region relay, selector and synchronization local',payload='private lookup extension; two fixed rounds'))
    proc=subprocess.Popen([sys.executable,'-m','vllm.entrypoints.openai.api_server','--model','/weights/model','--served-model-name','qwen','--port','8010','--host','127.0.0.1','--max-model-len','8192','--gpu-memory-utilization','.80','--enforce-eager','--disable-log-requests','--no-enable-prefix-caching','--dtype','bfloat16'],stdout=(OUT/'server.log').open('w'),stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+600
        while True:
            try:
                with urllib.request.urlopen('http://127.0.0.1:8010/health',timeout=2):break
            except OSError:
                if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Model server failed readiness')
                time.sleep(2)
        exchange('warmup');infer((0,'Write FINAL: A.',17))
        calibration=[exchange('probe')[1]['rpc_s'] for _ in range(30)]
        save(OUT/'relay.json',dict(rtt_s=calibration,region=os.getenv('MODAL_REGION')))
        for ci,(n,method,SCENARIO) in enumerate(cases):
            rate=.5
            path=OUT/f'cell-{ci:02}.json';events=[];pending={};zero=time.monotonic()+.1
            def harvest():
                for f in list(pending):
                    if f.done():
                        idx=pending.pop(f)
                        try:events.append(f.result())
                        except Exception as e:events.append(dict(idx=idx,error=repr(e)))
            with cf.ThreadPoolExecutor(max_workers=8) as pool:
                for idx in range(round(rate*64)):
                    due=zero+(int(idx/8)*16 if SCENARIO=='burst' else idx/rate);time.sleep(max(0,due-time.monotonic()));harvest()
                    if len(pending)>=8:events.append(dict(idx=idx,dropped=True));continue
                    pending[pool.submit(question,idx%48,n,method,due,idx)]=idx
                cf.wait(pending);harvest()
            save(path,dict(n=n,method=method,scenario=SCENARIO,rate=rate,events=events,rep=rep,offered=round(rate*64)))
            with urllib.request.urlopen('http://127.0.0.1:8010/metrics') as res:(OUT/f'metrics-{ci:02}.txt').write_bytes(res.read())
        save(OUT/'complete.json',{'cells':len(cases)})
    finally:
        proc.terminate();service.terminate();proc.wait(timeout=60);service.wait(timeout=15)
if __name__=='__main__':main()
