"""A serial timed schedule on each independent cross-region VM pair."""
import hashlib,json,math,os,random,subprocess,sys,time
from pathlib import Path
import modal

out=Path('/evidence')
def save(name,x):
    dst=out/name
    tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(x));tmp.replace(dst);subprocess.run(['sync','/evidence'],check=True)
def execute(sb,*cmd,timeout=90):
    p=sb.exec(*cmd,timeout=timeout);ans=p.stdout.read();err=p.stderr.read()
    if p.wait():raise RuntimeError(f'{cmd[0]} failed: {err[-800:]}')
    return ans
def main():
    rep=int(sys.argv[1]);attempt=sys.argv[2] if len(sys.argv)>2 else 'first';bundle=json.loads(Path('/opt/tasks.json').read_text())
    cohort=[t for t in bundle['tasks'] if t['repetition']==rep];random.Random(20261031+rep).shuffle(cohort)
    app=modal.App.lookup('agentroute-five-experiments')
    img=modal.Image.debian_slim(python_version='3.12').apt_install('iproute2','tcpdump').add_local_file('/opt/node.py','/opt/node.py',copy=True)
    hosts=[];registered=[];accepted=[]
    try:
        for i,region in enumerate(['us-east','us-west']):
            vol=modal.Volume.from_name(f'agentroute-five-net-r{rep}-{attempt}-n{i}',create_if_missing=True,version=2)
            argv=['python','/opt/node.py','server'] if i else ['sleep','infinity']
            sb=modal.Sandbox.create(*argv,app=app,image=img,runtime='vm',cpu=1,memory=2048,timeout=28800,region=region,encrypted_ports=[8000] if i else [],volumes={'/evidence':vol})
            hosts.append(sb);registered.append(dict(id=sb.object_id,volume=vol.name,region=region));save('hosts.json',registered)
            assert execute(sb,'printenv','MODAL_REGION').strip()==region
        sender,receiver=hosts;url=receiver.tunnels()[8000].url
        def shape(constrained):
            for sb in hosts:
                if constrained:execute(sb,'tc','qdisc','replace','dev','eth0','root','netem','delay','25ms','rate','10mbit')
                else:sb.exec('tc','qdisc','del','dev','eth0','root').wait()
        checks=[]
        execute(sender,'python','/opt/node.py','validate','--url',url,'--out','/evidence/warmup-validation.json',timeout=240)
        for mode in [False,True,False]:
            shape(mode);execute(sender,'python','/opt/node.py','validate','--url',url,'--out','/evidence/validation.json',timeout=240)
            checks.append(json.loads(sender.filesystem.read_text('/evidence/validation.json')))
        delta=(checks[1]['rtt_median_s']-(checks[0]['rtt_median_s']+checks[2]['rtt_median_s'])/2)*1000
        save('validation.json',dict(rows=checks,added_ms=delta))
        if not (35<=delta<=65 and 8.5<=checks[1]['upload_mbit_s_median']<=11.5):raise ValueError('Link validation outside frozen tolerances')
        for t in cohort:
            key=t['task_id'];shape(t['mode']=='constrained');rate=bundle['rates'][str(t['agents'])+'/'+t['mode']][t['load']]
            plan=dict(task=t,records=bundle['records'][t['method']],url=url,rate=rate,agents=t['agents'],steady_s=max(60,math.ceil(1000/rate)),warmup_s=10,scheduling_seed=20261031+rep)
            duration=plan['steady_s']+110
            sender.filesystem.write_text(json.dumps(plan),'/tmp/plan.json')
            capture=receiver.exec('tcpdump','-i','eth0','-U','-s','128','-w','/evidence/'+key+'.pcap','tcp','port','8000',timeout=duration)
            try:execute(sender,'python','/opt/node.py','run','--plan','/tmp/plan.json','--out','/evidence/'+key,timeout=duration)
            finally:
                receiver.exec('pkill','-INT','tcpdump').wait();capture.wait();save(key+'-capture.json',{'stderr':capture.stderr.read()})
            m=json.loads(sender.filesystem.read_text('/evidence/'+key+'/metrics.json'));assert m['scheduled']>=1000 and not m['unfinished']
            save(key+'.json',m);accepted.append(key);save('progress.json',{'accepted':accepted,'expected':len(cohort)})
    except BaseException as e:
        save('failure.json',{'type':type(e).__name__,'detail':str(e)[:800]});raise
    finally:
        for sb in hosts:sb.terminate(wait=True)
        save('shutdown.json',[dict(id=sb.object_id,exit=sb.poll()) for sb in hosts])

if __name__=='__main__': main()
