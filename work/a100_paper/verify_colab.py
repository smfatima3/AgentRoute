"""Test the shipped .ipynb from a clean directory, including export and frozen sparse checkouts."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path
from unittest.mock import patch
from make_colab import TARGET,BUNDLE
nb=json.loads(TARGET.read_bytes())
cells={c["id"]:"".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"}
for k,c in cells.items():compile(c,k,"exec")
assert len(set(c["id"] for c in nb["cells"]))==len(nb["cells"])
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    root=base/"vm"; drive=base/"drive"
    scope={}
    exec(cells["bootstrap-code"],scope)
    exec(cells["embedded-data"].replace('Path("/content/agentroute_a100_colab")',"Path("+repr(str(root))+")"),scope)
    assert (root/"inputs/notebook_source.ipynb").read_bytes()==TARGET.read_bytes()
    manifest=json.loads((root/"PACKAGE_SHA256.json").read_bytes())
    for name,sha in manifest.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
    for p in root.rglob("*.py"):compile(p.read_bytes(),str(p),"exec")
    with zipfile.ZipFile(root/"inputs/historical_subset.zip") as partial,zipfile.ZipFile(BUNDLE/"prior_evidence.zip") as original:
        assert set(json.loads(partial.read("FULL_HISTORICAL_SHA256.json")))==set(original.namelist())-{"SHA256.json"}
        assert len([n for n in partial.namelist() if n.endswith("/metrics.json")])==48
    os.environ.update(GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_COUNT="1",GIT_CONFIG_KEY_0="safe.directory",GIT_CONFIG_VALUE_0="*")
    # A fresh interpreter keeps module paths and bytecode identical to a first use.
    prog='''
import sys
from pathlib import Path
sys.path.insert(0, str(Path("runner").resolve()))
from heldout import upstream_repo
from common import panels,plan
for name in ("agentnet","card","safesieve","selforg"):
 d=upstream_repo(name);assert (d/name/".git/index").is_file()
 assert any((d/name).rglob("*.py"))
assert not list((d/"agentnet").rglob("*.mp4"))
assert sum(len(plan(s,m)) for s,m in panels())==5930
'''
    subprocess.run([sys.executable,"-B","-c",prog],cwd=root,check=True)
    # Exercise configuration with a simulated mounted Drive and no compute peer.
    gm=types.ModuleType("google.colab")
    gm.drive=types.SimpleNamespace(mount=lambda *args:None)
    google=types.ModuleType("google")
    google.colab=gm
    fcntl=types.ModuleType("fcntl")
    fcntl.LOCK_EX,fcntl.LOCK_NB,fcntl.LOCK_UN=2,4,8
    fcntl.flock=lambda *args:None
    ipython=types.ModuleType("IPython")
    dis=types.ModuleType("IPython.display")
    dis.display=lambda *a:None
    drive.mkdir()
    cfg=cells["configure"].replace('Path("/content/drive/MyDrive")',"Path("+repr(str(drive))+")")
    with patch.dict(sys.modules,{"google":google,"google.colab":gm,"fcntl":fcntl,"IPython":ipython,"IPython.display":dis}):
        exec(cfg,scope)
        assert scope["STAGES"]==["e3","e5","heldout"]
        assert scope["RESULTS"].is_dir() and scope["EXPORTS"].is_dir()
        assert not scope["active"]()
    # Supply a Windows-only flock shim to the export subprocess; Linux supplies fcntl.
    shim=base/"shim";shim.mkdir()
    (shim/"fcntl.py").write_text("LOCK_EX=2\nLOCK_NB=4\nLOCK_UN=8\ndef flock(*args): pass\n")
    scope["env"]["PYTHONPATH"]=str(shim)
    scope["env"]["PYTHONDONTWRITEBYTECODE"]="1"
    exec(cells["export"],scope)
    dest=scope["package"]
    assert dest.parent==drive/"AgentRoute_A100_Colab/exports" and "partial" in dest.name
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert z.read("AgentRoute_A100_Colab.ipynb")==TARGET.read_bytes()
        coverage=json.loads(z.read("results/report/coverage.json"))
        assert not coverage["complete"] and coverage["panels"]["shared/transport"]["accepted"]==0
        assert all(x["accepted"]==0 for x in coverage["panels"].values())
        assert "inputs/transport_input.json" in z.namelist() and "inputs/upstream-objects.zip" in z.namelist()
    assert dest.with_suffix(".zip.sha256").read_text().split()[0]==hashlib.sha256(dest.read_bytes()).hexdigest()
    # Reattach the same mounted Drive after losing the runtime's local files.
    second=base/"vm2"
    scope["install_payload"](scope["PAYLOAD"],scope["FROZEN_HASH"],second)
    scope["ROOT"]=second
    with patch.dict(sys.modules,{"google":google,"google.colab":gm,"fcntl":fcntl,"IPython":ipython,"IPython.display":dis}):
        exec(cfg,scope)
    assert dest.is_file() and dest.is_relative_to(scope["EXPORTS"])
    print("Single-file hydration, all four pinned offline source checkouts, 5,930 units, persistent configuration, archive/reopen and byte-identical notebook reconstruction passed.")
