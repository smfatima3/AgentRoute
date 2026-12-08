import ast,base64,contextlib,hashlib,importlib.util,io,json,os,pathlib,re,shutil,subprocess,sys,tempfile,types,zipfile
from unittest.mock import patch
root=pathlib.Path.cwd()
d=root/'outputs/sagemaker_test1'
nb=json.loads((d/'AgentRoute_CrossRegion.ipynb').read_text())
meta=nb['metadata']['agentroute']
raw=base64.b64decode(meta['payload'],validate=True)
assert raw==(d/'AgentRoute_CrossRegion_Terminal.zip').read_bytes() and hashlib.sha256(raw).hexdigest()==meta['sha256']
bash=r'C:\Program Files\Git\bin\bash.exe'
bash_tests=0
def testbash(code):
    global bash_tests
    subprocess.run([bash,'-n'],input=code.encode(),check=True,timeout=20)
    bash_tests+=1
for c in nb['cells']:
    s=''.join(c['source'])
    if c['cell_type']=='code':
        if s.startswith('%%bash\n'):testbash(s.split('\n',1)[1])
        else:compile(s,c['id'],'exec')
    else:
        for snippet in re.findall(r'```bash\n(.*?)```',s,re.S):testbash(snippet)
with tempfile.TemporaryDirectory() as tmp:
    tmp=pathlib.Path(tmp)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.testzip() is None
        gpu=z.read("ec2_gpu.py").decode()
        assert '":/tmp/ec2-peer-ca.pem:ro"' in gpu
        assert 'REQUESTS_CA_BUNDLE="/tmp/ec2-peer-ca.pem"' in gpu
        assert "/study/ec2-peer-ca.pem" not in gpu
        for name in z.namelist():
            assert pathlib.Path(name).name==name
            s=z.read(name).decode()
            if name.endswith('.py'):compile(s,name,'exec')
            if name.endswith('.sh'):testbash(s)
        assert z.read('AgentRouteCrossRegionPolicy.json')==(d/'AgentRouteCrossRegionPolicy.json').read_bytes()
        assert len(json.loads(z.read('AgentRouteCrossRegionPolicy.json'))['Statement'])==9
        z.extractall(tmp)
    deps=root/'outputs/agentroute_five_experiments'
    (tmp/'study').mkdir()
    shutil.copy(deps/'AWS_TRANSPORT_INVENTORY.json',tmp)
    shutil.copy(deps/'transport_input.json',tmp/'study')
    with zipfile.ZipFile(d/'launch-inputs.zip') as z:
        z.extract('study/e4-prior-index.json',tmp)
    (tmp/'runs/e5-frozen').mkdir(parents=True)
    shutil.copy(deps/'E5_PRIVATE_VERIFICATION.json',tmp/'runs/e5-frozen/verification.json')
    with patch.dict(sys.modules,fcntl=types.SimpleNamespace(flock=lambda *a:None,LOCK_EX=1,LOCK_NB=2)):
        spec=importlib.util.spec_from_file_location('operator_test',tmp/'cross_region_cli.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        cap=io.StringIO()
        with contextlib.redirect_stdout(cap):assert not mod.progress()
        assert '4 prior + 0 AWS / 60' in cap.getvalue() and '48 prior + 0 AWS / 90' in cap.getvalue() and '12/12' in cap.getvalue()
print('Passed notebook, embedded payload, policy, Python compilation, historical progress and',bash_tests,'Bash syntax checks.')
