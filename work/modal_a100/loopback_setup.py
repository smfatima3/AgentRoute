"""Configure the held-out virtualenv to supply the frozen client's local bearer header."""
import json
import os
from pathlib import Path
import subprocess
import time
def setup():
    client="/paper/.envs/client/bin/python"
    site=Path(subprocess.check_output([client,"-c","import sysconfig;print(sysconfig.get_path('purelib'))"],text=True).strip())
    p=site/"agentroute_loopback.pth"
    line="import os,secrets; os.environ.setdefault('VLLM_API_KEY',secrets.token_hex(32))\n"
    if p.exists() and p.read_text()!=line:raise RuntimeError("Conflicting client configuration")
    tmp=p.with_suffix(".new")
    tmp.write_text(line);tmp.replace(p)
    subprocess.run([client,"-c","import os; assert len(os.environ['VLLM_API_KEY'])>20"],check=True)
    root=Path("/evidence/provider");root.mkdir(parents=True,exist_ok=True)
    (root/("loopback-setup-"+str(time.time_ns())+".json")).write_text(json.dumps(dict(service="http://127.0.0.1:8010",scope="heldout client virtualenv",secret_persisted=False)))
if __name__=="__main__":setup()

