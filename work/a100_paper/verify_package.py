"""Exercise the notebook core without claiming GPU or dedicated physical-host measurements."""
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch
here=Path(__file__).resolve().parent
release=here.parents[1]/"outputs/agentroute_a100"
bundle=release/"AgentRoute_A100"
sys.path.insert(0,str(bundle/"runner"))
import common,report,heldout,receiver,campaign
def digest_stream(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def require(c,msg):
    if not c:raise AssertionError(msg)
notebook=common.read(bundle/"AgentRoute_A100.ipynb")
for c in notebook["cells"]:
    if c["cell_type"]=="code":compile("".join(c["source"]),c["id"],"exec")
assert '"export"' in "".join(notebook["cells"][-1]["source"])
for p in [*(bundle/"runner").glob("*.py"),*(bundle/"study").rglob("*.py")]:
    compile(p.read_bytes(),str(p),"exec")
bash=Path(r"C:\Program Files\Git\bin\bash.exe")
subprocess.run([bash,"-n"],input=(bundle/"runner/peer.sh").read_bytes(),check=True)
counts={f"{m}/{s}":len(common.plan(s,m)) for s,m in common.panels()}
assert sum(counts.values())==5930 and counts["14B/heldout"]==1540
for stage,model in common.panels():assert len(set(common.plan(stage,model)))==len(common.plan(stage,model))
for stage in ("live","e4"):
    for rep in range(3):assert len(common.cells(stage,rep))==(10 if stage=="e4" else 45)
import private_quality,independent_parser
with zipfile.ZipFile(bundle/"prior_evidence.zip") as z:
    manifest=json.loads(z.read("SHA256.json"))
    assert set(manifest)|{"SHA256.json"}==set(z.namelist())
    for n,h in manifest.items():
        with z.open(n) as f:require(digest_stream(f)==h,n)
    import re
    rows=[n for n in manifest if re.fullmatch(r"experiment3/shard[01]/\d+-\d+-[a-z_]+\.json",n)]
    assert len(rows)==1008 and all(report.independent_score(json.loads(z.read(n))) for n in rows)
    historical_raw=json.loads(z.read(rows[0]))
    print("Historical archive hashes, independent scoring of 1,008 rows, frozen matrices and notebook/shell/Python syntax passed.",flush=True)
with tempfile.TemporaryDirectory() as tmp:
    scratch=Path(tmp)
    # Load authentic pinned Git objects using the normal fit entry point.
    oldenv=os.environ.copy()
    os.environ.update(GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_COUNT="1",GIT_CONFIG_KEY_0="safe.directory",GIT_CONFIG_VALUE_0="*")
    with patch.object(heldout,"OUT",scratch/"offline"):
        for name in ["card","safesieve","agentnet","selforg"]:
            dest=heldout.upstream_repo(name)
            assert (dest/name/".git").is_dir()
    os.environ.clear();os.environ.update(oldenv)
    # Test the actual TLS receiver and sender on loopback as an engineering fixture.
    if sys.platform=="win32":
        import types
        # The Linux resource sampler is unused by the TLS probe.
        sys.modules["resource"]=types.ModuleType("resource")
    import physical_node
    openssl=Path(r"C:\Program Files\Git\usr\bin\openssl.exe")
    cert=scratch/"cert.pem";key=scratch/"key.pem"
    cmd=[openssl,"req","-new","-x509","-newkey","rsa:2048","-nodes","-days","1","-subj","/CN=localhost","-addext","subjectAltName=IP:127.0.0.1","-config",str(Path(r"C:\Program Files\Git\mingw64\etc\ssl\openssl.cnf")),"-keyout",key,"-out",cert]
    subprocess.run(cmd,check=True,capture_output=True)
    (scratch/"token").write_text("test-fixture")
    server=receiver.listener(("127.0.0.1",0),scratch)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f"https://127.0.0.1:{server.server_port}/payload"
    try:
        with patch.dict(os.environ,AR_CA=str(cert),AR_TOKEN="test-fixture"),physical_node.Session() as session:
            assert physical_node.rpc(session,url,b"raw evidence")["request_body_bytes"]==12
        with patch.dict(os.environ,AR_CA=str(cert),AR_TOKEN="wrong"),physical_node.Session() as session:
            try:physical_node.rpc(session,url,b"x")
            except RuntimeError as exc:assert "403" in str(exc)
            else:raise AssertionError("credential mismatch accepted")
    finally:server.shutdown();server.server_close();thread.join()
    root=scratch/"fixture";root.mkdir();out=root/"results";out.mkdir()
    shutil.copytree(bundle/"inputs",root/"inputs")
    files={"inputs/notebook_source.ipynb":common.sha(root/"inputs/notebook_source.ipynb")}
    common.save(root/"PACKAGE_SHA256.json",files)
    with patch.object(report,"ROOT",root),patch.object(report,"OUT",out),patch.object(common,"OUT",out),patch.object(campaign,"OUT",out):
        k=common.plan("transport")[0];t=common.read(common.DATA/"transport_input.json")["tasks"][0]
        w=common.attempt("transport","shared");metrics=w/"metrics.json"
        common.save(metrics,dict(completed_per_s=1,delivery_goodput_queries_per_s=1,failure_fraction=0,all_http_body_bytes=128))
        cap=w/"peer.pcap";frame=b"\0"*12+b"\x08\x00"+b"\x45\0\x00\x3c"+b"\0"*16
        cap.write_bytes(struct.pack("<IHHIIII",0xa1b2c3d4,2,4,0,0,128,1)+struct.pack("<IIII",1,0,len(frame),74)+frame)
        common.commit("transport","shared",k,[metrics,cap],rep=t["repetition"])
        assert report.pcap_bytes(cap)==60 and common.done("transport","shared",k)
        key=historical_raw["question"],historical_raw["seed"],historical_raw["method"]
        key="-".join(map(str,key))
        source=common.attempt("e3","8B")/"row.json";common.save(source,historical_raw)
        common.commit("e3","8B",key,[source])
        with patch.dict(os.environ,AGENTROUTE_BACKUP=str(scratch/"mirror")):
            campaign.snapshot()
            assert (scratch/"mirror"/source.relative_to(out)).read_bytes()==source.read_bytes()
        dest=report.archive()
        with zipfile.ZipFile(dest) as z:
            assert "partial" in dest.name and z.testzip() is None
            assert json.loads(z.read("results/report/coverage.json"))["panels"]["shared/transport"]["accepted"]==1
            assert "AgentRoute_A100.ipynb" in z.namelist()
        # Corruption is preserved in an export explicitly marked for review.
        b=source.read_bytes();source.write_bytes(b.replace(b'"question"',b'"quextion"',1))
        dest=report.archive()
        assert "needs-review" in dest.name
    print("Four offline upstreams, authenticated TLS, invalid-token rejection, resume, backup, partial export and corruption handling passed.",flush=True)
package=release/"AgentRoute_A100_Paper_Package.zip"
with zipfile.ZipFile(package) as z:
    names=set(z.namelist());prefix="AgentRoute_A100/"
    manifest=json.loads(z.read(prefix+"PACKAGE_SHA256.json"))
    assert names=={prefix+n for n in [*manifest,"PACKAGE_SHA256.json","AgentRoute_A100.ipynb"]}
    for n,h in manifest.items():
        with z.open(prefix+n) as f:require(digest_stream(f)==h,n)
    assert z.read(prefix+"AgentRoute_A100.ipynb")==z.read(prefix+"inputs/notebook_source.ipynb")
assert common.sha(package)==package.with_suffix(".zip.sha256").read_text().split()[0]
print("Delivered ZIP and sidecar verified.",package.stat().st_size,flush=True)
