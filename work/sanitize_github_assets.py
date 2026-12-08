"""Sanitize public copies only, preserving original private evidence and redaction lineage."""
import hashlib,io,json,re,zipfile
from pathlib import Path
from prepare_github_transfer import SECRET,BASE,REPO,ASSETS
CHANGES=[]
def sha(x):return hashlib.sha256(x).hexdigest()
def sanitize(raw,name):
 if raw[:4] in [b'PK\x03\x04',b'PK\x05\x06']:
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   revised={};changed=False;removed=[]
   for e in z.infolist():
    if e.is_dir():continue
    if '.git' in Path(e.filename.replace('\\','/')).parts:
     removed.append(e.filename);changed=True;continue
    old=z.read(e);new=sanitize(old,name+'!'+e.filename);revised[e.filename]=new
    changed|=old!=new
   if not changed:return raw
   if 'TRANSFER_MANIFEST.json' in revised:
    manifest=json.loads(revised['TRANSFER_MANIFEST.json'])
    for path in list(manifest):
     if path not in revised:del manifest[path]
     else:manifest[path]={'sha256':sha(revised[path]),'bytes':len(revised[path])}
    revised['TRANSFER_MANIFEST.json']=json.dumps(manifest,indent=2).encode()
   buf=io.BytesIO()
   with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for path,data in revised.items():out.writestr(path,data)
   new=buf.getvalue();CHANGES.append({'path':name,'reason':'sanitized nested source and/or removed Git object metadata','private_original_sha256':sha(raw),'public_sha256':sha(new),'removed_git_metadata_files':len(removed)})
   return new
 if SECRET.search(raw):
  if Path(name).suffix.lower() not in ['.py','.json','.jsonl','.txt','.md','.log','.err','.toml','.yaml','.yml','.ipynb','.sh','.ps1','.cfg','.ini']:
   raise RuntimeError('Credential-like content in unsupported binary: '+name)
  new=SECRET.sub(b'REDACTED_CREDENTIAL',raw)
  CHANGES.append({'path':name,'reason':'embedded credential removed from public copy only','private_original_sha256':sha(raw),'public_sha256':sha(new)})
  return new
 return raw
def verify(raw,name):
 if raw[:4] in [b'PK\x03\x04',b'PK\x05\x06']:
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   if z.testzip():raise RuntimeError('Corrupt public ZIP '+name)
   for e in z.infolist():
    if not e.is_dir():verify(z.read(e),name+'!'+e.filename)
 elif SECRET.search(raw):raise RuntimeError('Public secret scan failed '+name)
def main():
 manifest=json.loads((REPO/'data/RELEASE_ASSETS.json').read_text())
 for asset in manifest['assets']:
  p=ASSETS/asset['file'];old=p.read_bytes();new=sanitize(old,p.name)
  if old!=new:
   temp=p.with_suffix('.sanitized');temp.write_bytes(new);temp.replace(p)
  verify(new,p.name);asset.update(sha256=sha(new),bytes=len(new),secret_scan='PASSED_RECURSIVE',public_redactions=old!=new)
  print(json.dumps({'asset':p.name,'bytes':len(new),'sanitized':old!=new}),flush=True)
 for p in REPO.rglob('*'):
  if not p.is_file() or '.git' in p.relative_to(REPO).parts:continue
  old=p.read_bytes();new=sanitize(old,str(p.relative_to(REPO)))
  if old!=new:p.write_bytes(new)
  verify(new,str(p.relative_to(REPO)))
 (REPO/'data/RELEASE_ASSETS.json').write_text(json.dumps(manifest,indent=2))
 (REPO/'data/PUBLIC_REDACTIONS.json').write_text(json.dumps({'note':'Measured scientific outcomes are unchanged. Only public copies are sanitized. Original private hashes are retained for audit. Git object metadata is omitted from public data archives; pinned upstream revision identifiers and source remain available. Frozen original provenance may reference the private original bytes; use this explicit mapping for redacted artifacts.','changes':CHANGES},indent=2))
 inventory=json.loads((REPO/'data/SOURCE_TRANSFER_MANIFEST.json').read_text())
 for r in inventory:
  p=REPO/r['repository_path'];newhash=sha(p.read_bytes())
  if r['sha256']!=newhash:r.update(private_source_sha256=r['sha256'],sha256=newhash,public_redaction=True,bytes=p.stat().st_size)
 (REPO/'data/SOURCE_TRANSFER_MANIFEST.json').write_text(json.dumps(inventory,indent=2))
 (ASSETS/'SECRET_SCAN.json').write_text(json.dumps({'status':'PASSED','recursive_archive_scan':True,'public_changes':len(CHANGES),'original_private_evidence_preserved':True},indent=2))
 print('Public transfer verified; originals preserved.',flush=True)
if __name__=='__main__':main()
