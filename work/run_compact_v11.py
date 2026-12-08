"""One bounded compact campaign; no automatic scale-out. Secrets exist only in memory."""
import hashlib,json,os,secrets,shutil,sys,time
from datetime import datetime,timezone
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent
OLD=BASE/'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9'
sys.path.insert(0,str(OLD))
from modal_runner.images import images
from modal_runner.recovery import retrieve_export,download
from modal_agentroute import await_server
SOURCE=BASE/'work/agentroute_compact_v11'
OUT=BASE/'outputs/agentroute_compact_v11'

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temp.replace(path)

def execute(sb,*args,timeout=600,secret=None):
    kw={'timeout':timeout,'stderr':modal.stream_type.StreamType.STDOUT}
    if secret:kw['secrets']=[secret]
    process=sb.exec(*map(str,args),**kw)
    for line in process.stdout:print(line,end='',flush=True)
    if process.wait():raise RuntimeError('Remote stage failed; preserved logs identify the stage')

def main():
    operation=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+secrets.token_hex(3)
    folder=OUT/'runs'/operation;folder.mkdir(parents=True)
    package=BASE/'work/compact_builds'/operation
    package.mkdir(parents=True)
    for name in ['agentroute','scripts','configs','requirements','tests','evidence_data','data','compact_data','imported_v9','source_metadata']:
        shutil.copytree(SOURCE/name,package/name,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
    for name in ['pyproject.toml','PACKAGE_INFO.json','AGENTS.md','checkpoint_reuse.json','V10_EXECUTED_SOURCE_MANIFEST.json']:
        shutil.copy2(SOURCE/name,package/name)
    hashes={p.relative_to(package).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob('*')) if p.is_file()}
    save(package/'MANIFEST.sha256.json',hashes)
    c=json.loads((package/'configs/compact.json').read_text());manifest=json.loads((package/'compact_data/manifest.json').read_text())
    window=json.loads((package/'configs/execution_window.json').read_text())
    deadline=datetime.fromisoformat(window['hard_deadline_utc'].replace('Z','+00:00')).timestamp()
    if deadline-time.time()<900:raise RuntimeError('Insufficient authorized time remains; no resources launched')
    plan={'operation_id':operation,'model':c['models'][0],'revision':manifest['models'][c['models'][0]],
        'max_model_len':32768,'tensor_parallel_size':1,'gpu':'L40S',
        'volume_name':'agentroute-compact-v11-'+operation.lower(),'stage':'compact_campaign',
        'gpu_timeout_s':min(32400,int(deadline-time.time()-120)),'inference_budget_s':int(deadline-time.time()-300),'held_out_inference':True,'prefix_caching':False,
        'source_manifest_sha256':hashlib.sha256((package/'MANIFEST.sha256.json').read_bytes()).hexdigest()}
    state={'plan':plan,'status':'preparing','cpu_sandbox':None,'gpu_sandbox':None,'cleanup_errors':[]}
    save(folder/'session.json',state);save(OUT/'latest_run.json',{'session':str(folder/'session.json')})
    cpu=gpu=volume=gpu_logs=None;failure=None;export_ready=False
    try:
        with modal.enable_output():
            app=modal.App.lookup('agentroute-codex',create_if_missing=True)
            volume=modal.Volume.from_name(plan['volume_name'],create_if_missing=True)
            # Reuse only model caches. The completed v9 experiment volume is untouched.
            client_cache=modal.Volume.from_name('agentroute-codex-1-7b-v9-local-client-cache')
            server_cache=modal.Volume.from_name('agentroute-codex-1-7b-v9-local-gpu-cache')
            gpu_logs=modal.Volume.from_name(plan['volume_name']+'-gpu-logs',create_if_missing=True)
            cpu_image,gpu_image=images(package)
            cpu_image=cpu_image.run_commands('/opt/client/bin/python -m pip install -r /opt/package/requirements/evidence-math.lock',
                '/opt/client/bin/python -m pip check')
            cpu=modal.Sandbox.create('sleep','infinity',app=app,image=cpu_image,cpu=2,memory=8192,
                timeout=min(86400,int(deadline-time.time())),volumes={'/work':volume,'/hf':client_cache,'/legacy':modal.Volume.from_name('agentroute-codex-1-7b-v9-local')})
            state['cpu_sandbox']=cpu.object_id;state['cpu_created_unix_s']=time.time();save(folder/'session.json',state)
            execute(cpu,'python','-c',"import shutil;shutil.copytree('/opt/package','/work/project')")
            sources=[]
            for method in ['safesieve','card','selforg','agentnet']:
                sources+=['--source',method+'=/legacy/project/upstream/'+method]
            execute(cpu,'/opt/client/bin/python','/work/project/scripts/bootstrap.py',*sources,timeout=600)
            # Actual pinned upstream fixtures and local guards run before GPU launch.
            execute(cpu,'/opt/client/bin/python','-m','pytest','/work/project/tests/test_evidence_policy.py',
                '/work/project/tests/test_compact.py','/work/project/tests/test_output_contract.py','/work/project/tests/test_statistics.py',
                '-q','-p','no:cacheprovider','--basetemp','/work/test-tmp',timeout=600)
            plan['gpu_timeout_s']=min(32400,int(deadline-time.time()-120))
            if plan['gpu_timeout_s']<900:raise RuntimeError('Time exhausted during preflight')
            key=secrets.token_urlsafe(32)
            gpu=modal.Sandbox.create('/opt/gpu/bin/python','/opt/package/scripts/serve_evidence.py',
                '--plan-json',json.dumps(plan),app=app,image=gpu_image,gpu='L40S',cpu=4,memory=16384,
                timeout=plan['gpu_timeout_s'],encrypted_ports=[8000],secrets=[modal.Secret.from_dict({'VLLM_API_KEY':key})],
                volumes={'/hf':server_cache,'/gpu-logs':gpu_logs})
            state.update(gpu_sandbox=gpu.object_id,status='loading',gpu_created_unix_s=time.time());save(folder/'session.json',state)
            origin=gpu.tunnels()[8000].url.rstrip('/')
            await_server(gpu,origin,plan['model'],key,timeout=600)
            secret=modal.Secret.from_dict({'VLLM_API_KEY':key,'AGENTROUTE_BASE_URL':origin+'/v1'})
            state.update(status='running',inference_started_unix_s=time.time());save(folder/'session.json',state)
            execute(cpu,'/opt/client/bin/python','/work/project/scripts/compact_campaign.py',timeout=max(60,int(deadline-time.time()-120)),secret=secret)
            state['status']='complete'
    except BaseException as exc:
        failure=exc;state.update(status='failed',error_type=type(exc).__name__)
    finally:
        if gpu:
            try:gpu.terminate(wait=True);state['gpu_stopped']=True;state['gpu_stopped_unix_s']=time.time()
            except Exception as exc:state['cleanup_errors'].append('gpu_stop:'+type(exc).__name__)
        if cpu:
            try:
                cpu.filesystem.write_text(json.dumps(plan),'/tmp/plan.json')
                execute(cpu,'python','/opt/control/modal_runner/remote.py','export','--plan','/tmp/plan.json',timeout=300)
                export_ready=True
            except Exception as exc:state['cleanup_errors'].append('export:'+type(exc).__name__)
            try:cpu.terminate(wait=True);state['cpu_stopped']=True;state['cpu_stopped_unix_s']=time.time()
            except Exception as exc:state['cleanup_errors'].append('cpu_stop:'+type(exc).__name__)
        save(folder/'session.json',state)
        if export_ready:
            try:state['download']=retrieve_export(volume,operation,folder);state['export_verified']=True
            except Exception as exc:state['cleanup_errors'].append('download:'+type(exc).__name__)
        if gpu:
            for name in ['server.log','serving_preflight.json','resource_samples.jsonl','effective_command.json']:
                try:download(gpu_logs,operation+'/'+name,folder/name,timeout=60)
                except Exception as exc:state['cleanup_errors'].append('gpu_log_'+name+':'+type(exc).__name__)
        save(folder/'session.json',state)
        print(json.dumps({'session':str(folder/'session.json'),'status':state['status'],
            'gpu_stopped':state.get('gpu_stopped',False),'cleanup_errors':state['cleanup_errors']}),flush=True)
    if failure:raise failure
    if state['cleanup_errors']:raise RuntimeError('Inspect cleanup errors before further GPU work')

if __name__=='__main__':main()
