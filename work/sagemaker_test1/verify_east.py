import ast,base64,contextlib,hashlib,io,itertools,json,os,random,re,subprocess,sys,tempfile,types,zipfile
from pathlib import Path
from unittest.mock import Mock, patch
repo=Path.cwd()
nb=json.loads((repo/"outputs/sagemaker_test1/AgentRoute_E4_Physical_Transport_US_East.ipynb").read_text())
m=nb["metadata"]["agentroute_east"]; raw=base64.b64decode(m["files"],validate=True)
assert hashlib.sha256(raw).hexdigest()==m["sha256"]
bash=r"C:\Program Files\Git\bin\bash.exe"
def syntax(s): subprocess.run([bash,"-n"],input=s.encode(),check=True)
for c in nb["cells"]:
    s="".join(c["source"])
    if c["cell_type"]=="code":
        if s.startswith("%%bash"):syntax(s.split("\n",1)[1])
        else:compile(s,c["id"],"exec")
    else:
        for cmd in re.findall(r"```bash\n(.*?)```",s,re.S):syntax(cmd)
with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(io.BytesIO(raw)) as z:
    root=Path(d);z.extractall(root)
    for name in z.namelist():
        s=z.read(name).decode()
        assert "us-west-" not in s and "e5-frozen" not in s and "AWS_TRANSPORT_INVENTORY" not in s
        if name.endswith(".py"):compile(s,name,"exec")
    syntax(z.read("run-east.sh").decode())
    controller=z.read("ec2_study.py").decode()
    assert 'os.environ,SSL_CERT_FILE=str(cert),STUDY_REP=str(rep)' in controller
    assert '"-e","STUDY_REP"' in controller and 'root.parent/"runs/network-controller.lock"' in controller
    assert "for rep in range(3)" in controller and "AWS us-east-1 to us-east-1" in z.read("ec2_transport.py").decode()
    assert b":/tmp/ec2-peer-ca.pem:ro" in z.read("ec2_gpu.py")
    panel=ast.parse(z.read("fault_panel_east.py"))
    waiter=next(node for node in panel.body if isinstance(node,ast.FunctionDef) and node.name=="wait_for_model")
    def exercise_startup(ready_at, exit_at=None):
        elapsed=0
        def advance(seconds):
            nonlocal elapsed
            elapsed+=seconds
        def health(url,timeout):
            assert url=="http://127.0.0.1:8010/health" and timeout==2
            if elapsed<ready_at:raise ConnectionRefusedError()
            return contextlib.nullcontext()
        env=dict(time=types.SimpleNamespace(monotonic=lambda:elapsed,sleep=advance),
                 urllib=types.SimpleNamespace(request=types.SimpleNamespace(urlopen=health)))
        exec(compile(ast.Module(body=[waiter],type_ignores=[]),"wait_for_model","exec"),env)
        proc=Mock()
        proc.poll.side_effect=lambda: 7 if exit_at is not None and elapsed>=exit_at else None
        with contextlib.redirect_stdout(io.StringIO()):
            env["wait_for_model"](proc)
        return elapsed
    assert exercise_startup(1100)==1100
    try:exercise_startup(1100,exit_at=4)
    except RuntimeError as exc:assert "code 7 after 4s" in str(exc)
    else:raise AssertionError("early server exit went undetected")
    try:exercise_startup(3000)
    except TimeoutError as exc:assert "within 2700s" in str(exc)
    else:raise AssertionError("unready server passed the startup limit")
    assert json.loads(z.read("AgentRouteEastRegionPolicy.json"))==json.loads((repo/"outputs/sagemaker_test1/AgentRouteEastRegionPolicy.json").read_text())
    (root/"study").mkdir()
    (root/"study/transport_input.json").write_bytes((repo/"outputs/agentroute_five_experiments/transport_input.json").read_bytes())
    with patch.dict(sys.modules,fcntl=types.SimpleNamespace()):
        g=dict(__file__=str(root/"east_cli.py"),__name__="east_test")
        exec(compile(z.read("east_cli.py"),"east_cli","exec"),g)
    with contextlib.redirect_stdout(io.StringIO()): assert g["status"]()==(0,0)
    def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
    for rep in range(3):
        expect=g["tasks"](rep)
        assert len(expect)==30
        for mode in ("ordinary","constrained"):
            cases=list(itertools.product([4],["dense","cascade"],["normal","burst","slow","unavailable_once","middleware"]))
            random.Random(812+rep).shuffle(cases)
            directory=root/"runs"/f"e4-{mode}-{rep}"
            for ci,(n,method,sc) in enumerate(cases):save(directory/f"cell-{ci:02}.json",dict(n=n,method=method,scenario=sc,rep=rep,events=[{}]*32,offered=32))
            save(directory/"complete.json",dict(cells=10))
        for tid in expect:
            trans=root/"runs/transport"; attempt=f"attempt-{rep}"; peer=f"fixture{rep}"
            save(trans/attempt/"validation.json",dict(passed=True,peer=peer))
            save(trans/attempt/tid/"metrics.json",dict(scheduled=1000,unfinished=0))
            cap=root/"runs/captures"/peer/(tid+".pcap");cap.parent.mkdir(parents=True,exist_ok=True);cap.write_bytes(tid.encode())
            save(trans/("accepted-"+tid+".json"),dict(task=tid,cohort="AWS us-east-1 to us-east-1",attempt=attempt,peer=peer,capture=dict(path=cap.name,sha256=hashlib.sha256(cap.read_bytes()).hexdigest(),bytes=cap.stat().st_size)))
    with contextlib.redirect_stdout(io.StringIO()):assert g["status"](True)==(60,90)
    cap.write_bytes(b"corrupt")
    with contextlib.redirect_stdout(io.StringIO()):
        try:g["status"](True)
        except AssertionError:pass
        else:raise RuntimeError("corrupt capture accepted")
print("Passed notebook/Python/Bash validation, region and shared-lock checks, 0/0 startup, 60/90 completion and corrupt-capture rejection using fixtures.")
