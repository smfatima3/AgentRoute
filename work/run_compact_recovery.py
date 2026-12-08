"""Recover into a new volume; restart only after checking the preserved ledger."""
import hashlib,json,os,secrets,shutil,sys,time
from datetime import datetime,timezone
from pathlib import Path
import modal
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
sys.path.insert(0,str(BASE/'work/v9_local/clean_release_check_final/agentroute_modal_codex_v9'))
from modal_runner.images import images
from modal_runner.recovery import retrieve_export,download
from modal_agentroute import await_server
def save(path,obj):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2)+'\n')
def execute(sb,*args,timeout=600,secret=None):
    kw={'timeout':timeout,'stderr':modal.stream_type.StreamType.STDOUT}
    if secret:kw['secrets']=[secret]
    proc=sb.exec(*map(str,args),**kw)
    for line in proc.stdout:print(line,end='',flush=True)
    if proc.wait():raise RuntimeError('Remote recovery stage failed')
def main():
    oldpath=OUT/'runs/20261030T003932-2d1f10/session.json';old=json.loads(oldpath.read_text())
    package=BASE/'work/compact_builds'/old['plan']['operation_id'];window=json.loads((OUT/'EXECUTION_WINDOW.json').read_text())
    hard=datetime.fromisoformat(window['hard_deadline_utc'].replace('Z','+00:00')).timestamp()
    operation=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-resume';folder=OUT/'runs'/operation;folder.mkdir(parents=True)
    plan=dict(old['plan'],operation_id=operation,volume_name='agentroute-compact-v11-'+operation.lower(),stage='explicit_interruption_recovery')
    state={'plan':plan,'status':'recovering','previous_session':str(oldpath),'cpu_sandbox':None,'gpu_sandbox':None,'cleanup_errors':[]}
    save(folder/'session.json',state);save(OUT/'recovery_run.json',{'session':str(folder/'session.json')})
    cpu=gpu=volume=gpu_logs=None;failure=None;export_ready=False
    try:
        with modal.enable_output():
            app=modal.App.lookup('agentroute-codex',create_if_missing=True);volume=modal.Volume.from_name(plan['volume_name'],create_if_missing=True)
            client_cache=modal.Volume.from_name('agentroute-codex-1-7b-v9-local-client-cache');server_cache=modal.Volume.from_name('agentroute-codex-1-7b-v9-local-gpu-cache')
            gpu_logs=modal.Volume.from_name(plan['volume_name']+'-gpu-logs',create_if_missing=True)
            ci,gi=images(package)
            ci=ci.run_commands('/opt/client/bin/python -m pip install -r /opt/package/requirements/evidence-math.lock','/opt/client/bin/python -m pip check')
            ci=ci.add_local_dir(BASE/'work/compact_recovery','/opt/recovery',copy=True,ignore=['**/__pycache__/**'])
            cpu=modal.Sandbox.create('sleep','infinity',app=app,image=ci,cpu=2,memory=8192,timeout=max(600,int(hard-time.time())),
                volumes={'/work':volume,'/hf':client_cache,'/old':modal.Volume.from_name(old['plan']['volume_name'])})
            state.update(cpu_sandbox=cpu.object_id,cpu_created_unix_s=time.time());save(folder/'session.json',state)
            execute(cpu,'python','-c',"import shutil;shutil.copytree('/old/project','/work/project')",timeout=300)
            execute(cpu,'/opt/client/bin/python','/opt/recovery/inspect.py',timeout=180)
            (folder/'recovery_inspection.json').write_text(cpu.filesystem.read_text('/work/recovery_inspection.json'),encoding='utf-8')
            state['status']='awaiting_local_ledger_check';save(folder/'session.json',state)
            limit=time.time()+600
            while not (folder/'PROCEED.json').exists():
                if time.time()>limit:raise RuntimeError('Recovery ledger review deadline; GPU not launched')
                time.sleep(2)
            # Snapshot recovery runner only after local inspection; experiment source remains unchanged.
            cpu.filesystem.write_text((BASE/'work/compact_recovery/resume.py').read_text(encoding='utf-8'),'/tmp/compact_resume.py')
            previous_gpu=old['gpu_stopped_unix_s']-old['gpu_created_unix_s']
            plan['gpu_timeout_s']=min(int(32400-previous_gpu),int(hard-time.time()-180))
            if plan['gpu_timeout_s']<600:raise RuntimeError('No authorized GPU time remains')
            key=secrets.token_urlsafe(32)
            gpu=modal.Sandbox.create('/opt/gpu/bin/python','/opt/package/scripts/serve_evidence.py','--plan-json',json.dumps(plan),
                app=app,image=gi,gpu='L40S',cpu=4,memory=16384,timeout=plan['gpu_timeout_s'],encrypted_ports=[8000],
                secrets=[modal.Secret.from_dict({'VLLM_API_KEY':key})],volumes={'/hf':server_cache,'/gpu-logs':gpu_logs})
            state.update(status='loading',gpu_sandbox=gpu.object_id,gpu_created_unix_s=time.time());save(folder/'session.json',state)
            origin=gpu.tunnels()[8000].url.rstrip('/');await_server(gpu,origin,plan['model'],key,timeout=600)
            secret=modal.Secret.from_dict({'VLLM_API_KEY':key,'AGENTROUTE_BASE_URL':origin+'/v1','RECOVERY_STOP_UNIX':str(old['cpu_stopped_unix_s'])})
            state.update(status='running',inference_started_unix_s=time.time());save(folder/'session.json',state)
            save(OUT/'latest_run.json',{'session':str(folder/'session.json')})
            execute(cpu,'/opt/client/bin/python','/tmp/compact_resume.py',timeout=max(60,int(hard-time.time()-180)),secret=secret)
            state['status']='complete'
    except BaseException as exc:failure=exc;state.update(status='failed',error_type=type(exc).__name__)
    finally:
        if gpu:
            try:gpu.terminate(wait=True);state.update(gpu_stopped=True,gpu_stopped_unix_s=time.time())
            except Exception as exc:state['cleanup_errors'].append('gpu_stop:'+type(exc).__name__)
        if cpu:
            try:
                cpu.filesystem.write_text(json.dumps(plan),'/tmp/export_plan.json')
                execute(cpu,'python','/opt/control/modal_runner/remote.py','export','--plan','/tmp/export_plan.json',timeout=240);export_ready=True
            except Exception as exc:state['cleanup_errors'].append('export:'+type(exc).__name__)
            try:cpu.terminate(wait=True);state.update(cpu_stopped=True,cpu_stopped_unix_s=time.time())
            except Exception as exc:state['cleanup_errors'].append('cpu_stop:'+type(exc).__name__)
        save(folder/'session.json',state)
        if export_ready:
            try:state['download']=retrieve_export(volume,operation,folder,timeout=120);state['export_verified']=True
            except Exception as exc:state['cleanup_errors'].append('download:'+type(exc).__name__)
        if gpu:
            for name in ['server.log','serving_preflight.json','resource_samples.jsonl','effective_command.json']:
                try:download(gpu_logs,operation+'/'+name,folder/name,timeout=60)
                except Exception as exc:state['cleanup_errors'].append(name+':'+type(exc).__name__)
        save(folder/'session.json',state);print(json.dumps(state),flush=True)
    if failure:raise failure
if __name__=='__main__':main()
