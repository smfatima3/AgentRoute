"""Portable, read-only verification: python verify_compact_archive.py ARCHIVE.zip"""
import hashlib,json,sys,zipfile
from pathlib import Path
def main():
    path=Path(sys.argv[1])
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('MANIFEST.sha256.json'))
        assert len(z.namelist())==len(set(z.namelist()))==len(manifest)+1
        for name,info in manifest.items():
            raw=z.read(name)
            assert len(raw)==info['bytes'] and hashlib.sha256(raw).hexdigest()==info['sha256'],name
    print(json.dumps({'archive':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'verified_members':len(manifest)}))
if __name__=='__main__':main()
