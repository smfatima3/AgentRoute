from pathlib import Path
import json,zlib,base64,ast
src=Path(__file__).resolve().parent
dst=src.parents[1]/'outputs/sagemaker_test1'
nb=json.loads((dst/'AgentRoute_Pending_Experiments.ipynb').read_text())
def setcell(i,s):
    nb['cells'][i]['source']=s.strip().splitlines(keepends=True)
def body(i):return ''.join(nb['cells'][i]['source'])
def text(n):return (src/n).read_text(encoding='utf-8-sig')
client="""import json, ssl, urllib.request
from pathlib import Path
class Peer:
    def __init__(self):
        root=Path(__file__).resolve().parent
        cfg=json.loads((root/'.aws-study-peer/active.json').read_text())
        self.ident=cfg['id']
        self.urls={str(p):'https://'+cfg['host']+':'+str(p) for p in (8000,8001,8002)}
        self.data=cfg['data'];self._control=cfg['control']
        self.ctx=ssl.create_default_context(cafile=str(root/cfg['cert']))
    def command(self,op,**kwargs):
        q=urllib.request.Request(self.urls['8002'],data=json.dumps(dict(op=op,**kwargs)).encode(),headers={'Authorization':self._control,'Content-Type':'application/json'})
        with urllib.request.urlopen(q,context=self.ctx,timeout=300 if op=='files' else 45) as r:return json.load(r)
"""
receiver=text('peer.py').replace('import hashlib','import ssl, shutil\nimport hashlib').replace('"eth0"','os.environ["STUDY_IFACE"]').replace('MODAL_REGION','AWS_REGION').replace('"us-west"','"us-west-2"')
receiver=receiver.replace('    if op == "shape":','''    if op == "files":
        result={}
        for p in root.iterdir():
            if p.is_file():
                with p.open("rb") as f: result[p.name]={"size":p.stat().st_size,"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
        return {"files":result}
    if op == "shape":''')
receiver=receiver.replace('    def do_POST(self):','''    def do_GET(self):
        if self.server.server_port!=8002 or not hmac.compare_digest(self.headers.get("Authorization",""),control_key):return self.send_error(403)
        name=self.path.removeprefix("/evidence/")
        if name!=Path(name).name or not (root/name).is_file():return self.send_error(404)
        with (root/name).open("rb") as f:
            self.send_response(200);self.send_header("Content-Length",str((root/name).stat().st_size));self.end_headers();shutil.copyfileobj(f,self.wfile)
    def do_POST(self):''')
receiver=receiver.replace('    for server in servers:\n        threading','    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)\n    ctx.load_cert_chain("/opt/ar/cert","/opt/ar/key")\n    for server in servers:\n        server.socket=ctx.wrap_socket(server.socket,server_side=True)\n        threading')
gpu=text('frozen_gpu.py').replace('from study_peer_client import Peer','from ec2_peer_client import Peer').replace('AWS test1 to Modal US-West','AWS test1 us-east-1 to EC2 us-west-2').replace('settings=dict(LINK_MODE','settings=dict(REQUESTS_CA_BUNDLE="/tmp/ec2-peer-ca.pem",LINK_MODE')
gpu=gpu.replace('cmd+=["-v",str(adapted/"fault_panel.py")','cmd+=["-v",str(root/json.loads((root/".aws-study-peer/active.json").read_text())["cert"])+":/tmp/ec2-peer-ca.pem:ro","-v",str(adapted/"fault_panel.py")')
trans=text('transport_aws.py').replace('from study_peer_client import Peer','from ec2_peer_client import Peer').replace('AWS test1 to Modal US-West','AWS test1 us-east-1 to EC2 us-west-2')
files={'ec2_study.py':text('ec2_study.py'),'ec2_peer_client.py':client,'ec2_receiver.py':receiver,'ec2_gpu.py':gpu,'ec2_transport.py':trans}
for name,s in files.items():compile(s,name,'exec')
blob=base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
setcell(0,"""# AgentRoute on AWS · remaining experiments
Run all cells on SageMaker **test1**. The notebook keeps the completed E1–E3 and E5 evidence, resumes E4, and runs the remaining transport cases between SageMaker in us-east-1 and a temporary EC2 receiver in us-west-2. It uses the notebook’s AWS execution role. The US-West c6i.large instance, its disk, public IPv4 and cross-region traffic incur AWS charges. The two measured workloads share the link sequentially. Keep test1 running. Closing Jupyter leaves the controller active.""")
setcell(1,body(1).replace(",'peer-verification-public.pem'",""))
setcell(4,"## Install the AWS receiver and launch scripts")
setcell(5,body(5).split('runners=json.loads')[0]+"runners=json.loads(zlib.decompress(base64.b64decode("+repr(blob)+")))\nfor name,source in runners.items():\n    path=ROOT/name\n    if not path.exists() or path.read_text()!=source:\n        tmp=path.with_suffix('.install'); tmp.write_text(source); tmp.replace(path)\nprint('AWS controller ready.')")
setcell(6,"""## Start the remaining work
The preflight uses the instance role to identify a west-region subnet and AMI. The controller checks EC2 launch permissions, restricts receiver ingress to test1’s public egress IP, and records its instance ID. Execution progress and failure details go to logs/aws-controller.log. Packet captures are copied back and verified before termination. If that export fails, the controller requests a stop and retains the receiver disk for recovery. A 12-hour guest shutdown bounds the receiver runtime during an interruption.""")
setcell(7,"""from ec2_study import probe
verification=read('runs/e5-frozen/verification.json')
assert verification['distinct_repeat_records']==12
print('E5 verified:',sum(x['match_answer'] for x in verification['results']),'of 12 answers matched.')
if held('network-controller.lock'):
    print('A network controller already owns the study lock.')
elif Path('runs/transport/complete.json').exists() and all(Path(f'runs/e4-frozen-{m}-{r}/complete.json').exists() for m in ('ordinary','constrained') for r in range(3)):
    print('Fault and transport panels already complete.')
else:
    subnet,ami=probe()
    print('West-region subnet and AMI:',subnet['SubnetId'],ami)
    subprocess.run(['docker','image','inspect','vllm/vllm-openai:v0.8.5'],env=dict(os.environ,DOCKER_HOST='unix://'+str(ROOT/'.containers/socket')),check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['docker','image','inspect','agentroute-test1-transport:1'],check=True,stdout=subprocess.DEVNULL)
    start('ec2_study.py',[],'aws-controller.log')
""")
setcell(9,body(9).replace("('notebook-e5.log','notebook-network.log')","('aws-controller.log','ec2-faults.log','ec2-transport.log')"))
for c in nb['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
p=dst/'AgentRoute_AWS_Only.ipynb'; p.write_text(json.dumps(nb,indent=1),encoding='utf-8');print(p,p.stat().st_size)
