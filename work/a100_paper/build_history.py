"""Build the portable, immutable prior-evidence archive from known result paths."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/agentroute_a100"
STUDY = ROOT / "outputs/agentroute_five_experiments"
MODAL = ROOT / "outputs/sagemaker_test1/modal_evidence"
OUT.mkdir(exist_ok=True)
files = {}
def add_tree(folder, prefix, include=lambda p: True):
    for path in sorted(folder.rglob("*")):
        if path.is_file() and include(path):
            files[prefix + "/" + path.relative_to(folder).as_posix()] = path

add_tree(MODAL, "modal", lambda p: p.suffix in {".json",".jsonl",".pcap",".txt"} and p.name != "resources.json")
add_tree(STUDY/"experiment3_verified","experiment3")
add_tree(STUDY/"live_results","live",lambda p:p.name.startswith("cell-") and p.suffix==".json")
for name in ("E5_INDEPENDENT_SCORE_AUDIT.json","E5_PRIVATE_VERIFICATION.json","E12_LIVE_PAIRED.json","AWS_TRANSPORT_INVENTORY.json","live_results/cells.json"):
    files[name]=STUDY/name
v12=ROOT/"outputs/agentroute_v12_completion"
add_tree(v12/"statistics/20261102T055243Z","heldout/statistics")
# Include the hashed raw artifacts referenced by the original quality report.
import csv
with files["heldout/statistics/QUESTION_RESULTS.csv"].open() as src:
    hashes={r["raw_sha256"] for r in csv.DictReader(src)}
for h in hashes:
    path,=(v12/"analysis_inputs/raw").glob(h+".*")
    files["heldout/raw/"+path.name]=path
for name in ("experiment3/experiment3.tar.gz",):
    assert files[name].is_file()
prior_ids={key for batch in json.loads((STUDY/"AWS_TRANSPORT_INVENTORY.json").read_bytes()) for key in batch["ids"]}
for suffix in ("metrics.json","raw.json"):
    assert prior_ids <= {p.parent.name for p in MODAL.glob("*/*/"+suffix)}
assert prior_ids <= {p.stem for p in MODAL.glob("*/*.pcap")}
assert len(prior_ids)==48
assert len(list((STUDY/"live_results").glob("*/*/cell-*.json")))==270
assert sum(x.endswith(".json") and re.search(r"/\d+-(17|29|43)-[a-z_]+\.json$",x) is not None for x in files)==1008
manifest={}
sensitive=re.compile(rb'(?:\b(?:as|ak)-[A-Za-z0-9]{20,}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|Authorization:\s*(?:Bearer\s+)?[a-zA-Z0-9_-]{24,})',re.I)
dest=OUT/"prior_evidence.zip"
with zipfile.ZipFile(dest.with_suffix(".part"),"w",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
    for name,path in sorted(files.items()):
        digest=hashlib.sha256()
        tail=b""
        with path.open("rb") as src, archive.open(name,"w",force_zip64=True) as out:
            for chunk in iter(lambda:src.read(2**20),b""):
                if sensitive.search(tail+chunk):raise ValueError("Review archived data for credentials: "+name)
                tail=chunk[-128:]
                digest.update(chunk)
                out.write(chunk)
        if name.startswith("heldout/raw/") and digest.hexdigest()!=path.stem:raise ValueError("Raw hash mismatch "+name)
        manifest[name]=digest.hexdigest()
    archive.writestr("SHA256.json",json.dumps(manifest,sort_keys=True))
dest.with_suffix(".part").replace(dest)
print("Historical files",len(manifest),"zip bytes",dest.stat().st_size)
