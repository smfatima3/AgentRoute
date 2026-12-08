"""Bounded user-authorized finish; one L40S and durable five-minute evidence exports."""
import hashlib,json,secrets,sys,time,threading,zipfile
from datetime import datetime
from pathlib import Path
import modal
from run_compact_recovery import BASE,OUT,images,save,execute,await_server,retrieve_export,download

def main():
    prior_timer=json.loads((OUT/'GPU_TIMER.json').read_text()) if (OUT/'GPU_TIMER.json').exists() else None
    if prior_timer and time.time()>=prior_timer['cutoff_unix_s']:raise RuntimeError('User GPU timer expired; do not restart')
    oldpath=OUT/'runs/20261030T053602-resume/session.json';old=json.loads(oldpath.read_text())
    priorpaths=sorted((OUT/'runs').glob('*/session.json'));prior=[json.loads(p.read_text()) for p in priorpaths]
    if any(s.get('cpu_sandbox') and not s.get('cpu_stopped') or s.get('gpu_sandbox') and not s.get('gpu_stopped') for s in prior):raise RuntimeError('Existing quality resource still running')
    used_gpu=sum(s['gpu_stopped_unix_s']-s['gpu_created_unix_s'] for s in prior if s.get('gpu_sandbox'))
    window=json.loads((OUT/'EXECUTION_WINDOW.json').read_text());hard=datetime.fromisoformat(window['hard_deadline_utc'].replace('Z','+00:00')).timestamp()
    operation=time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'-finish';folder=OUT/'runs'/operation;folder.mkdir(parents=True)
    plan=dict(old['plan'],operation_id=operation,volume_name='agentroute-compact-v11-'+operation.lower(),stage='authorized_second_recovery')
    state={'plan':plan,'status':'preparing','previous_sessions':[str(p) for p in priorpaths],'prior_gpu_allocated_s':used_gpu,'cleanup_errors':[]}
    save(folder/'session.json',state);save(OUT/'finish_run.json',{'session':str(folder/'session.json')})
    cpu=gpu=volume=gpu_logs=None;failure=None;export_ready=False;stop_snap=threading.Event();snapshot_thread=None
    try:
        with modal.enable_output():
            app=modal.App.lookup('agentroute-compact-v11-finish',create_if_missing=True)
            package=BASE/'work/compact_builds/20261030T003932-2d1f10';ci,gi=images(package)
            ci=ci.run_commands('/opt/client/bin/python -m pip install -r /opt/package/requirements/evidence-math.lock','/opt/client/bin/python -m pip check')
            ci=ci.add_local_dir(BASE/'work/compact_recovery','/opt/recovery',copy=True,ignore=['**/__pycache__/**'])
            recovered=OUT/'salvage_20261030/quality.zip';verified=json.loads((OUT/'salvage_20261030/quality_verification.json').read_text())
            if hashlib.sha256(recovered.read_bytes()).hexdigest()!=verified['sha256']:raise RuntimeError('Recovered archive changed')
            ci=ci.add_local_file(recovered,'/opt/recovery/quality.zip',copy=True)
            volume=modal.Volume.from_name(plan['volume_name'],create_if_missing=True)
            gpu_logs=modal.Volume.from_name(plan['volume_name']+'-gpu-logs',create_if_missing=True)
            cpu=modal.Sandbox.create('sleep','infinity',app=app,image=ci,cpu=2,memory=8192,timeout=max(600,int(hard-time.time())),
                volumes={'/work':volume,'/hf':modal.Volume.from_name('agentroute-codex-1-7b-v9-local-client-cache')})
            state.update(cpu_sandbox=cpu.object_id,cpu_created_unix_s=time.time());save(folder/'session.json',state)
            execute(cpu,'python','-c',"import zipfile;zipfile.ZipFile('/opt/recovery/quality.zip').extractall('/work')",timeout=600)
            execute(cpu,'/opt/client/bin/python','-P','/opt/recovery/restore_git_metadata.py',timeout=120)
            execute(cpu,'/opt/client/bin/python','-P','/opt/recovery/inspect.py',timeout=180)
            (folder/'inspection.json').write_text(cpu.filesystem.read_text('/work/recovery_inspection.json'),encoding='utf-8')
            extension={'user_authorization':'Extend the window and finish; retain original aggregate caps',
                'previous_stop_unix_s':old['cpu_stopped_unix_s'],'admission_deadline_unix':datetime.fromisoformat(window['admission_deadline_utc'].replace('Z','+00:00')).timestamp(),
                'hard_deadline_utc':window['hard_deadline_utc'],'source_inference_changes':False}
            cpu.filesystem.write_text(json.dumps(extension),'/tmp/extension.json')
            execute(cpu,'/opt/client/bin/python','-P','/opt/recovery/resume2.py','--prepare',timeout=180)
            (folder/'resume_plan.json').write_text(cpu.filesystem.read_text('/work/project/recovery/v2/PLAN.json'),encoding='utf-8')
            state['status']='awaiting_local_ledger_review';save(folder/'session.json',state)
            until=time.time()+900
            while not (folder/'PROCEED.json').exists():
                if time.time()>until:raise RuntimeError('Local ledger review timeout; no GPU launched')
                time.sleep(2)
            plan['gpu_timeout_s']=min(2400,int(32400-used_gpu),int(hard-time.time()-180))
            if prior_timer:plan['gpu_timeout_s']=min(plan['gpu_timeout_s'],int(prior_timer['cutoff_unix_s']-time.time()))
            plan['user_gpu_time_limit_s']=2400
            if plan['gpu_timeout_s']<600:raise RuntimeError('Insufficient aggregate GPU budget')
            key=secrets.token_urlsafe(32)
            gpu=modal.Sandbox.create('/opt/gpu/bin/python','/opt/package/scripts/serve_evidence.py','--plan-json',json.dumps(plan),app=app,image=gi,
                gpu='L40S',cpu=4,memory=16384,timeout=plan['gpu_timeout_s'],encrypted_ports=[8000],
                secrets=[modal.Secret.from_dict({'VLLM_API_KEY':key})],
                volumes={'/hf':modal.Volume.from_name('agentroute-codex-1-7b-v9-local-gpu-cache'),'/gpu-logs':gpu_logs})
            state.update(status='loading',gpu_sandbox=gpu.object_id,gpu_created_unix_s=time.time());save(folder/'session.json',state)
            timer={'gpu_sandbox':gpu.object_id,'created_unix_s':state['gpu_created_unix_s'],
                'cutoff_unix_s':prior_timer['cutoff_unix_s'] if prior_timer else state['gpu_created_unix_s']+plan['gpu_timeout_s'],'provider_hard_timeout_s':plan['gpu_timeout_s'],
                'model_admission_deadline_unix_s':state['gpu_created_unix_s']+max(60,plan['gpu_timeout_s']-300),
                'authorization':'User explicitly requested a 40-minute GPU timer and checkpoints; no automatic restart after cutoff'}
            if prior_timer:
                timer['previous_gpu_timer']=prior_timer
                timer['model_admission_deadline_unix_s']=min(timer['model_admission_deadline_unix_s'],prior_timer['cutoff_unix_s']-300)
            save(OUT/'GPU_TIMER.json',timer);save(folder/'gpu_timer.json',timer)
            origin=gpu.tunnels()[8000].url.rstrip('/');await_server(gpu,origin,plan['model'],key,timeout=600)
            secret=modal.Secret.from_dict({'VLLM_API_KEY':key,'AGENTROUTE_BASE_URL':origin+'/v1','GPU_ADMISSION_UNIX':str(timer['model_admission_deadline_unix_s'])})
            state.update(status='running',inference_started_unix_s=time.time());save(folder/'session.json',state);save(OUT/'latest_run.json',{'session':str(folder/'session.json')})
            def snapshots():
                while not stop_snap.is_set():
                    try:
                        execute(cpu,'/opt/client/bin/python','-P','/opt/recovery/snapshot.py',timeout=180)
                        meta=json.loads(cpu.filesystem.read_text('/work/live_checkpoints/latest.json'))
                        raw=cpu.filesystem.read_bytes(meta['path'])
                        if len(raw)!=meta['bytes'] or hashlib.sha256(raw).hexdigest()!=meta['sha256']:raise RuntimeError('Live snapshot hash mismatch')
                        dest=folder/'live_checkpoints'/Path(meta['path']).name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(raw)
                        meta['local_path']=str(dest);save(folder/'live_checkpoints/latest.json',meta)
                    except Exception as exc:save(folder/'live_checkpoint_error.json',{'type':type(exc).__name__,'unix_s':time.time()})
                    if stop_snap.wait(300):break
            snapshot_thread=threading.Thread(target=snapshots,daemon=True);snapshot_thread.start()
            execute(cpu,'/opt/client/bin/python','-P','/opt/recovery/resume2.py',timeout=plan['gpu_timeout_s']+120,secret=secret)
            outcome=json.loads(cpu.filesystem.read_text('/work/project/results/final_stage_status.json'))
            state['status']='complete' if outcome['primary_complete'] else 'budget_limited'
            state['quality_outcome']=outcome
    except BaseException as exc:failure=exc;state.update(status='failed',error_type=type(exc).__name__)
    finally:
        stop_snap.set()
        if gpu:
            try:gpu.terminate(wait=True);state.update(gpu_stopped=True,gpu_stopped_unix_s=time.time())
            except Exception as exc:state['cleanup_errors'].append('gpu_stop:'+type(exc).__name__)
        if snapshot_thread:snapshot_thread.join(timeout=200)
        if cpu:
            try:
                cpu.filesystem.write_text(json.dumps(plan),'/tmp/export_plan.json')
                execute(cpu,'python','/opt/control/modal_runner/remote.py','export','--plan','/tmp/export_plan.json',timeout=240);export_ready=True
            except Exception as exc:state['cleanup_errors'].append('export:'+type(exc).__name__)
            try:cpu.terminate(wait=True);state.update(cpu_stopped=True,cpu_stopped_unix_s=time.time())
            except Exception as exc:state['cleanup_errors'].append('cpu_stop:'+type(exc).__name__)
        save(folder/'session.json',state)
        if export_ready:
            try:state['download']=retrieve_export(volume,operation,folder,timeout=180);state['export_verified']=True
            except Exception as exc:state['cleanup_errors'].append('download:'+type(exc).__name__)
        if gpu:
            for name in ['server.log','serving_preflight.json','resource_samples.jsonl','effective_command.json']:
                try:download(gpu_logs,operation+'/'+name,folder/name,timeout=90)
                except Exception as exc:state['cleanup_errors'].append(name+':'+type(exc).__name__)
        save(folder/'session.json',state);print(json.dumps(state),flush=True)
    if failure:raise failure
if __name__=='__main__':main()
