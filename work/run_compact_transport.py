"""Two regional CPU hosts, hard aggregate allocation cap, verified export/cleanup."""
import argparse,hashlib,json,os,secrets,sys,time,zipfile,urllib.request,threading,subprocess
from datetime import datetime,timezone
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;SOURCE=BASE/'work/compact_transport';OUT=BASE/'outputs/agentroute_compact_v11/transport'
sys.path.insert(0,str(BASE/'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9'))
from modal_runner.recovery import download

def save(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def execute(sb,*args,timeout=600,secret=None):
    kwargs={'timeout':timeout,'stderr':modal.stream_type.StreamType.STDOUT}
    if secret:kwargs['secrets']=[secret]
    proc=sb.exec(*map(str,args),**kwargs)
    for line in proc.stdout:print(line,end='',flush=True)
    if proc.wait():raise RuntimeError('Transport remote stage failed')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scope',choices=['auto','scaling','anchors'],default='auto');args=parser.parse_args()
    bundle=OUT/('anchor_trace_bundle.json' if args.scope=='anchors' else 'trace_bundle.json')
    if not bundle.exists():raise RuntimeError('Verified primary trace bundle required')
    parallel=args.scope=='auto' and json.loads(bundle.read_text(encoding='utf-8')).get('scope')=='development_scaling'
    if parallel:
        def prepare_anchors():
            try:
                while True:
                    latest=Path(json.loads((BASE/'outputs/agentroute_compact_v11/latest_run.json').read_text())['session']);quality=json.loads(latest.read_text())
                    if quality.get('export_verified') and quality.get('status')=='complete':break
                    if quality.get('status')=='failed':raise RuntimeError('Quality recovery failed; anchors unavailable')
                    time.sleep(20)
                py=str(BASE/'work/v10_venv/Scripts/python.exe')
                subprocess.run([py,str(BASE/'work/audit_compact.py')],cwd=BASE,check=True)
                subprocess.run([py,str(SOURCE/'prepare.py'),'--project',str(latest.parent/'raw_export/project'),
                    '--scope','primary_anchors','--output',str(OUT/'anchor_trace_bundle.json')],cwd=BASE,check=True)
            except Exception as exc:save(OUT/'anchor_preparation_error.json',{'error_type':type(exc).__name__})
        threading.Thread(target=prepare_anchors,daemon=True).start()
    window=json.loads((BASE/'outputs/agentroute_compact_v11/EXECUTION_WINDOW.json').read_text());hard=datetime.fromisoformat(window['hard_deadline_utc'].replace('Z','+00:00')).timestamp()
    operation=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S');out=OUT/'runs'/operation;out.mkdir(parents=True)
    state={'operation':operation,'status':'preparing','hosts':[],'cleanup_errors':[],'requested_cpu_physical_per_host':1,'max_cpu_physical_per_host':1,
        'requested_memory_GiB_per_host':2,'region_multiplier':1.75,'additional_vcpu_hours_cap':32,
        'estimated_max_32_vcpu_hours_CPU_RAM_USD':5.32,'pricing_source':'https://modal.com/docs/guide/region-selection',
        'regions':['us-east','us-west'],'bundle_sha256':hashlib.sha256(bundle.read_bytes()).hexdigest()}
    save(out/'session.json',state);save(OUT/'latest_run.json',{'session':str(out/'session.json')});hosts=[];volumes=[];key=secrets.token_urlsafe(32);failure=None
    try:
        with modal.enable_output():
            app=modal.App.lookup('agentroute-compact-v11-transport-finish',create_if_missing=True)
            image=(modal.Image.debian_slim(python_version='3.12').apt_install('iproute2').pip_install('numpy==2.2.6','psutil==7.2.2')
                .add_local_dir(SOURCE,'/app',copy=True,ignore=['**/__pycache__/**']).add_local_file(bundle,'/app/trace_bundle.json',copy=True)
                .env({'PYTHONUNBUFFERED':'1'}))
            reuse=OUT/'calibration_reuse.json'
            if reuse.exists():image=image.add_local_file(reuse,'/app/calibration_reuse.json',copy=True)
            preserved=OUT/'completed_scaling_cells.json'
            if args.scope=='scaling' and preserved.exists():image=image.add_local_file(preserved,'/app/completed_scaling_cells.json',copy=True)
            spent=0.
            for path in (OUT/'runs').glob('*/session.json'):
                if path==out/'session.json':continue
                prior=json.loads(path.read_text())
                if any(not h.get('stopped') for h in prior['hosts']):raise RuntimeError('Prior replay hosts still running')
                spent+=sum(2*(h['stopped_unix_s']-h['created_unix_s']) for h in prior['hosts'])
            remaining_vcpu_seconds=32*3600-spent
            if remaining_vcpu_seconds<4*900:raise RuntimeError('Replay budget cannot cover a useful remaining block')
            state.update(scope=args.scope,prior_replay_vcpu_hours=spent/3600);save(out/'session.json',state)
            for i,region in enumerate(state['regions']):
                if hard-time.time()<1800:raise RuntimeError('Insufficient remaining wall budget for transport')
                volume=modal.Volume.from_name('agentroute-compact-transport-'+operation.lower()+'-'+str(i),create_if_missing=True);volumes.append(volume)
                sb=modal.Sandbox.create('python','/app/host.py','--root','/work/host',app=app,image=image,region=region,
                    cpu=(1,1),memory=(2048,2048),timeout=min(int(remaining_vcpu_seconds/4),int(hard-time.time()-60)),encrypted_ports=[8000],
                    volumes={'/work':volume},secrets=[modal.Secret.from_dict({'TRANSPORT_KEY':key})])
                hosts.append(sb);state['hosts'].append({'id':sb.object_id,'region_requested':region,'created_unix_s':time.time(),'volume':volume.object_id});save(out/'session.json',state)
            endpoints=[sb.tunnels()[8000].url.rstrip('/') for sb in hosts]
            def rpc(endpoint,path,body):
                req=urllib.request.Request(endpoint+path,json.dumps(body).encode(),{'Content-Type':'application/json','X-Transport-Key':key})
                with urllib.request.urlopen(req,timeout=30) as response:return json.loads(response.read())
            for endpoint in endpoints:
                for _ in range(30):
                    try:rpc(endpoint,'/inspect',{});break
                    except Exception:time.sleep(1)
                else:raise RuntimeError('Transport host did not become ready')
            allocated_start=min(h['created_unix_s'] for h in state['hosts'])
            target=datetime.fromisoformat(window['target_finish_utc'].replace('Z','+00:00')).timestamp()
            replay_deadline=min(hard-1200,target-900,allocated_start+remaining_vcpu_seconds/4-300)
            state.update(status='running',replay_deadline_unix=replay_deadline);save(out/'session.json',state)
            secret=modal.Secret.from_dict({'TRANSPORT_KEY':key,'TRANSPORT_ENDPOINTS':json.dumps(endpoints)})
            execute(hosts[0],'python','/app/replay.py','--bundle','/app/trace_bundle.json','--output','/work/host/replay',
                '--scope',args.scope if args.scope!='auto' else ('scaling' if parallel else 'full'),'--deadline-unix',str(replay_deadline),
                *(['--rates-json','/app/calibration_reuse.json'] if reuse.exists() else []),
                *(['--completed-json','/app/completed_scaling_cells.json'] if args.scope=='scaling' and preserved.exists() else []),
                timeout=max(60,int(replay_deadline-time.time()+60)),secret=secret)
            if parallel:
                while not (OUT/'anchor_trace_bundle.json').exists() and time.time()<replay_deadline-600:
                    if (OUT/'anchor_preparation_error.json').exists():break
                    time.sleep(10)
                if (OUT/'anchor_trace_bundle.json').exists() and time.time()<replay_deadline-600:
                    hosts[0].filesystem.write_text((OUT/'anchor_trace_bundle.json').read_text(encoding='utf-8'),'/app/anchor_trace_bundle.json')
                    execute(hosts[0],'python','/app/replay.py','--bundle','/app/anchor_trace_bundle.json','--output','/work/host/anchors',
                        '--scope','anchors','--rates-json','/work/host/replay/protocol.json','--deadline-unix',str(replay_deadline),
                        timeout=max(60,int(replay_deadline-time.time()+60)),secret=secret)
                else:state['anchors_status']='unavailable_or_deadline'
            state['status']='finished'
    except BaseException as exc:failure=exc;state.update(status='failed',error_type=type(exc).__name__)
    finally:
        for i,sb in enumerate(hosts):
            try:
                endpoint=sb.tunnels()[8000].url.rstrip('/')
                req=urllib.request.Request(endpoint+'/quiesce',b'{}',{'Content-Type':'application/json','X-Transport-Key':key})
                with urllib.request.urlopen(req,timeout=30) as r:state['hosts'][i]['quiesce']=json.loads(r.read())
                execute(sb,'python','/app/archive.py','/work/host',timeout=180)
                state['hosts'][i]['export_created']=True
            except Exception as exc:state['cleanup_errors'].append(f'host{i}_export:'+type(exc).__name__)
            try:sb.terminate(wait=True);state['hosts'][i].update(stopped=True,stopped_unix_s=time.time())
            except Exception as exc:state['cleanup_errors'].append(f'host{i}_stop:'+type(exc).__name__)
            save(out/'session.json',state)
            if state['hosts'][i].get('export_created'):
                try:
                    download(volumes[i],'host.json',out/f'host{i}.json');meta=json.loads((out/f'host{i}.json').read_text())
                    state['hosts'][i]['download']=download(volumes[i],'host.zip',out/f'host{i}.zip',meta['sha256'],meta['bytes'],timeout=120)
                    with zipfile.ZipFile(out/f'host{i}.zip') as z:
                        manifest=json.loads(z.read('MANIFEST.sha256.json'))
                        if set(z.namelist())-{'MANIFEST.sha256.json'}!=set(manifest):raise RuntimeError('Transport export manifest incomplete')
                        for name,sha in manifest.items():
                            if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise RuntimeError('Transport export integrity mismatch')
                    state['hosts'][i]['export_verified']=True
                except Exception as exc:state['cleanup_errors'].append(f'host{i}_download:'+type(exc).__name__)
        state['allocated_vcpu_hours']=sum(2*(h.get('stopped_unix_s',time.time())-h['created_unix_s'])/3600 for h in state['hosts'])
        save(out/'session.json',state);print(json.dumps(state),flush=True)
    if failure:raise failure
    if state['cleanup_errors']:raise RuntimeError('Inspect transport cleanup errors')
if __name__=='__main__':main()
