"""Publish prepared public archives; verify GitHub's SHA-256 receipt."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / 'work/AgentRoute_publish'
ASSETS = ROOT / 'work/github_transfer_assets'
TARGET = 'smfatima3/AgentRoute'
TAG = 'evidence-2026-11-02'

def gh(*args):
    return subprocess.check_output(['gh', *args], text=True, encoding='utf-8')

def main():
    manifest = json.loads((REPO/'data/RELEASE_ASSETS.json').read_text())
    releases = json.loads(gh('api', f'repos/{TARGET}/releases'))
    release = next((r for r in releases if r['tag_name'] == TAG), None)
    if release is None:
        notes = ASSETS/'RELEASE_NOTES.md'
        notes.write_text('Qwen3-1.7B study snapshot: 1,540 retained held-out evaluations and statistical analysis. Includes raw results, failed attempts, historical evidence, source and per-file checksums. Physical transport remains incomplete (0/90 accepted at the latest verified observation); this prerelease is not a completed bottleneck study. MATH and SVAMP are excluded from the retained study but preserved in historical assets. Public copies redact an embedded third-party credential; see data/PUBLIC_REDACTIONS.json. Unfavorable findings are retained.\n')
        print(gh('release','create',TAG,'--repo',TARGET,'--target','codex/qwen3-1.7b-study','--prerelease','--title','Qwen3-1.7B quality results and raw evidence — 2026-11-02','--notes-file',str(notes)), flush=True)
    for asset in manifest['assets']:
        release = json.loads(gh('api', f'repos/{TARGET}/releases/tags/{TAG}'))
        remote = next((a for a in release['assets'] if a['name']==asset['file']), None)
        if remote is None:
            print('Uploading '+asset['file'], flush=True)
            gh('release','upload',TAG,str(ASSETS/asset['file']),'--repo',TARGET)
            release = json.loads(gh('api', f'repos/{TARGET}/releases/tags/{TAG}'))
            remote = next(a for a in release['assets'] if a['name']==asset['file'])
        expected = 'sha256:'+asset['sha256']
        if remote.get('digest') != expected:
            if remote.get('digest'):
                raise RuntimeError('Remote digest mismatch: '+asset['file'])
            verify_dir = ASSETS/'remote_verification'
            verify_dir.mkdir(exist_ok=True)
            gh('release','download',TAG,'--repo',TARGET,'--pattern',asset['file'],'--dir',str(verify_dir),'--clobber')
            actual = hashlib.sha256((verify_dir/asset['file']).read_bytes()).hexdigest()
            assert actual == asset['sha256'], asset['file']
        assert remote['size'] == asset['bytes'], asset['file']
        asset.update(remote_id=remote['id'],url=remote['browser_download_url'],remote_verified=True)
        (ASSETS/'UPLOAD_PROGRESS.json').write_text(json.dumps(manifest,indent=2))
        print('Verified '+asset['file'], flush=True)
    manifest.update(status='UPLOADED_REMOTE_VERIFIED',release_url=release['html_url'])
    (REPO/'data/RELEASE_ASSETS.json').write_text(json.dumps(manifest,indent=2))
    (ASSETS/'UPLOAD_PROGRESS.json').write_text(json.dumps(manifest,indent=2))
    print('All 13 archives uploaded and verified.',flush=True)

if __name__ == '__main__':
    main()
