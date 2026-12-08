"""Materialize the frozen payload on Colab's local disk. Keeps all measurements on Drive."""
import base64
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

def install_payload(encoded, expected_hash, root):
    package=base64.b64decode(encoded,validate=True)
    if hashlib.sha256(package).hexdigest()!=expected_hash:raise ValueError("Embedded study payload is corrupt")
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    def put(path,data):
        if path.is_file() and path.read_bytes()==data:return
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            f.write(data)
            temporary=Path(f.name)
        temporary.replace(path)
    sizes={}
    with tarfile.open(fileobj=io.BytesIO(package),mode="r:xz") as tar:
        for m in tar:
            if not m.isfile() or m.name in sizes or not (root/m.name).resolve().is_relative_to(root.resolve()):
                raise ValueError("Unexpected member in embedded package")
            data=tar.extractfile(m).read()
            put(root/m.name,data)
            sizes[m.name]=hashlib.sha256(data).hexdigest()
    # Rebuild the uploadable notebook from its frozen template and its own payload.
    nb=json.loads((root/"inputs/colab_template.json").read_bytes())
    cell=next(c for c in nb["cells"] if c["id"]=="embedded-data")
    chunks="(\n"+"".join('    "'+encoded[i:i+4096]+'"\n' for i in range(0,len(encoded),4096))+")"
    code="".join(cell["source"]).replace('"__STUDY_PAYLOAD__"',chunks).replace("__STUDY_DIGEST__",expected_hash)
    cell["source"]=code.splitlines(keepends=True)
    source=(json.dumps(nb,ensure_ascii=False,indent=1)+"\n").encode()
    put(root/"inputs/notebook_source.ipynb",source)
    sizes["inputs/notebook_source.ipynb"]=hashlib.sha256(source).hexdigest()
    put(root/"PACKAGE_SHA256.json",(json.dumps(sizes,sort_keys=True)+"\n").encode())
    return sizes
