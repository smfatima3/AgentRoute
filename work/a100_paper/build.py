"""Assemble a relocatable notebook, source, frozen inputs, read-only historical evidence."""
import csv
import ast
import hashlib
import itertools
import json
import os
import shutil
import zipfile
from pathlib import Path
from make_notebook import notebook

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
OUT=BASE/"outputs/agentroute_a100"
OUT.mkdir(exist_ok=True)
DIR=OUT/"AgentRoute_A100"
DIR.mkdir(exist_ok=True)
v12=BASE/"work/agentroute_v12"
code=v12/"package"
old=BASE/"outputs/agentroute_five_experiments"
def copy(src,name):
    dest=DIR/name;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)
def write(name,data):
    p=DIR/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(data,encoding="utf-8",newline="\n")
def jsonfile(name,data):write(name,json.dumps(data,indent=1))
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
for p in ("campaign.py","models.py","common.py","network.py","peer.sh","Dockerfile","receiver.py","heldout.py","report.py"):
    copy(HERE/p,"runner/"+p)
copy(HERE/"README.md","README.md")
for p in sorted((code/"agentroute").glob("*.py")):copy(p,"study/agentroute/"+p.name)
for name in ("compact","study","upstream"):copy(code/f"configs/{name}.json",f"study/configs/{name}.json")
for s in ("fit","math_score_worker"):copy(code/f"scripts/{s}.py",f"study/scripts/{s}.py")
for s in ("quality_statistics","private_quality","route_service"):
    copy(BASE/f"work/five_experiments/{s}.py",f"study/{s}.py")
copy(v12/"telemetry.py","study/telemetry.py")
audit=(BASE/"work/five_experiments/independent_score_audit.py").read_text()
parser=next(n for n in ast.parse(audit).body if isinstance(n,ast.FunctionDef) and n.name=="final")
write("study/independent_parser.py","import re\n"+ast.get_source_segment(audit,parser)+"\n")
for s in ("live_panel","fault_panel"):
    body=(BASE/f"work/five_experiments/{s}.py").read_text().split("def main():")[0]
    assert body.count("model='qwen'")==1
    write("study/"+s+".py",body.replace("model='qwen'","model=os.environ['AR_MODEL']"))
physical=(v12/"physical_node.py").read_text()
physical=physical.replace("import http.client,urllib.parse","import http.client,urllib.parse,ssl")
oldline="self.connection=cls(parsed.hostname,parsed.port,timeout=timeout)"
assert physical.count(oldline)==1
physical=physical.replace(oldline,"self.connection=cls(parsed.hostname,parsed.port,timeout=timeout,context=ssl.create_default_context(cafile=os.environ['AR_CA']))")
physical=physical.replace("{'Content-Type':'application/octet-stream'}","{'Content-Type':'application/octet-stream','Authorization':os.environ['AR_TOKEN']}")
physical=physical.replace("['sync','/evidence']","['sync',str(out)]").replace("physical_two_region_payload_replay","physical_distinct_host_payload_replay")
write("study/physical_node.py",physical)
copy(old/"transport_input.json","inputs/transport_input.json")
copy(code/"requirements/client.lock","inputs/client.lock")
mf=json.loads((code/"compact_data/manifest.json").read_text())
train=code/"imported_v9/data/mmlu/train.jsonl"
copy(train,"inputs/mmlu/train.jsonl")
for dataset in ("mmlu","bbh"):copy(code/f"compact_data/{dataset}/test.jsonl",f"inputs/{dataset}/test.jsonl")
trainhash=digest(train)
legacy=json.loads((code/"imported_v9/checkpoints/Qwen3-1.7B/mmlu/card/checkpoint.json").read_text())
assert legacy["data_files"]["mmlu/train.jsonl"]==trainhash
files={k:mf["files"][k] for k in ("mmlu/test.jsonl","bbh/test.jsonl")}
files["mmlu/train.jsonl"]=trainhash
assert all(digest(DIR/"inputs"/k)==v for k,v in files.items())
jsonfile("inputs/manifest.json",dict(models=mf["models"],files=files))
jsonfile("inputs/revisions.json",{"1.7B":mf["models"]["Qwen/Qwen3-1.7B"],"8B":"b968826d9c46dd6066d109eabc6255188de91218","14B":"40c069824f4251a91eefaf281ebe4c544efd3e18"})
v12out=BASE/"outputs/agentroute_v12_completion"
with next((v12out/"statistics").rglob("QUESTION_RESULTS.csv")).open() as f:keys={r["task_id"] for r in csv.DictReader(f)}
tasks=[t for t in json.loads((v12out/"analysis_inputs/campaign.lock.json").read_text())["tasks"] if t["task_id"] in keys]
assert len(tasks)==len(keys)==1540 and {t["dataset"] for t in tasks}=={"mmlu","bbh"}
jsonfile("inputs/heldout-plan.json",tasks)
jsonfile("inputs/historical.json",dict(cohort="Prior 1.7B Modal; historical MMLU/BBH archive",live_cells=270,private_rows=1008,e4_cells=4,e5_repeats=12,transport_cases_with_raw_metrics_pcap=48,heldout_rows=1540,aws_last_reported_transport=6,aws_new_transport_raw_verified_here=0))
up=DIR/"inputs/upstream-objects.zip"
with zipfile.ZipFile(up,"w",zipfile.ZIP_STORED) as z:
    for name,spec in json.loads((code/"configs/upstream.json").read_text()).items():
        d=code/"upstream"/name/".git"
        assert (d/"HEAD").read_text().strip()==spec["commit"]
        assert not (d/"objects/info/alternates").exists()
        for p in sorted((d/"objects").rglob("*")):
            if p.is_file():z.write(p,name+"/"+p.relative_to(d).as_posix())
        z.writestr(name+"/shallow",spec["commit"]+"\n")
nb=notebook()
jsonfile("AgentRoute_A100.ipynb",nb)
copy(DIR/"AgentRoute_A100.ipynb","inputs/notebook_source.ipynb")
history=OUT/"prior_evidence.zip"; target=DIR/history.name
if not target.exists():os.link(history,target)
if not os.path.samefile(target,history):
    target.unlink();os.link(history,target)
manifest={p.relative_to(DIR).as_posix():digest(p) for p in sorted(DIR.rglob("*")) if p.is_file() and p.name not in ("AgentRoute_A100.ipynb","PACKAGE_SHA256.json") and "__pycache__" not in p.parts}
jsonfile("PACKAGE_SHA256.json",manifest)
if __name__=="__main__":
    zipname=OUT/"AgentRoute_A100_Paper_Package.zip";tmp=zipname.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for n in sorted([*manifest,"AgentRoute_A100.ipynb","PACKAGE_SHA256.json"]):
            z.write(DIR/n,DIR.name+"/"+n,compress_type=zipfile.ZIP_STORED if n.endswith(".zip") else zipfile.ZIP_DEFLATED)
    tmp.replace(zipname);zipname.with_suffix(".zip.sha256").write_text(digest(zipname)+"  "+zipname.name+"\n")
    print(zipname,zipname.stat().st_size)
