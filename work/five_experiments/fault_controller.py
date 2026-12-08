"""Own one series of live GPU runs and its authenticated egress-constrained relay."""
import json,os,secrets,sys,time
from pathlib import Path
import modal
out=Path('/evidence');mode=sys.argv[1]
def store(name,value):
    p=out/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value));t.replace(p);os.sync()
def main():
    app=modal.App.lookup('agentroute-five-experiments')
    key=secrets.token_urlsafe(32);secret=modal.Secret.from_dict({'RELAY_SECRET':key})
    cpu=modal.Image.debian_slim(python_version='3.12').apt_install('iproute2').add_local_file('/opt/relay.py','/relay.py',copy=True)
    gpu=modal.Image.from_id(os.environ['LIVE_GPU_IMAGE'])
    weights=modal.Volume.from_name('agentroute-five-qwen17-pinned')
    hosts=[];catalog=[]
    try:
        relay=modal.Sandbox.create('python','/relay.py',app=app,image=cpu,runtime='vm',region='us-west',cpu=1,memory=1024,timeout=25000,encrypted_ports=[8000],secrets=[secret])
        hosts.append(relay);catalog.append(dict(role='relay',id=relay.object_id));store('resources.json',catalog)
        assert relay.exec('printenv','MODAL_REGION').stdout.read().strip()=='us-west'
        if mode=='constrained':
            proc=relay.exec('tc','qdisc','replace','dev','eth0','root','netem','delay','50ms','rate','10mbit')
            if proc.wait():raise RuntimeError('Could not apply egress shaping')
        store('qdisc.json',{'value':relay.exec('tc','-s','qdisc','show','dev','eth0').stdout.read()})
        url=relay.tunnels()[8000].url
        for rep in range(3):
            vol=modal.Volume.from_name(f'agentroute-e4-{mode}-r{rep}-v1',create_if_missing=True,version=2)
            env=modal.Secret.from_dict({'RELAY_URL':url,'LINK_MODE':mode})
            sb=modal.Sandbox.create('python3','/study/fault_panel.py','0',str(rep),app=app,image=gpu,gpu='L40S',region='us-east',cpu=4,memory=16384,timeout=7200,volumes={'/weights':weights,'/evidence':vol},secrets=[secret,env])
            hosts.append(sb);catalog.append(dict(role='gpu',id=sb.object_id,volume=vol.name));store('resources.json',catalog)
            sb.wait();catalog[-1]['exit_code']=sb.poll();store('resources.json',catalog)
            if sb.returncode:raise RuntimeError('GPU failed: '+sb.stderr.read()[-500:])
            if 'complete.json' not in [e.path for e in vol.iterdir('/')]:raise RuntimeError('Missing completion receipt')
        store('complete.json',{'replicates':3})
    except BaseException as exc:
        store('failure.json',{'error':str(exc)[:1000]});raise
    finally:
        for sb in reversed(hosts):
            if sb.poll() is None:sb.terminate(wait=True)
        store('shutdown.json',[{'id':s.object_id,'exit':s.poll()} for s in hosts])
if __name__=='__main__':main()
