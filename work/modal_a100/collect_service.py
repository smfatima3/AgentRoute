"""One bounded CPU task for all 22 evidence shards. No periodic deployment or GPU."""
from pathlib import Path
import modal
prefix="agentroute-paper-a100-dec01"
app=modal.App("agentroute-a100-results-dec01")
labels=[f"quality-{m}" for m in ("8b","14b")]
labels += [f"heldout-{m}-0" for m in ("8b","14b")]
labels += [f"transport-shared-{r}" for r in range(3)]
labels += [f"{s}-{m}-{r}" for s,ms in (("e4",("1.7b","8b","14b")),("live",("8b","14b"))) for m in ms for r in range(3)]
sources={k:modal.Volume.from_name(prefix+"-"+k,create_if_missing=True,version=2).with_mount_options(read_only=True) for k in labels}
dest=modal.Volume.from_name(prefix+"-final",create_if_missing=True,version=2)
image=modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    src=Path(__file__).resolve().parent
    bundle=src.parents[1]/"outputs/agentroute_a100/AgentRoute_A100"
    for group in ("study","runner","inputs"):
        image=image.add_local_dir(bundle/group,"/paper/"+group,copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
    for f in ("PACKAGE_SHA256.json","README.md"):
        image=image.add_local_file(bundle/f,"/paper/"+f,copy=True)
    image=image.add_local_dir(src,"/implementation",copy=True,ignore=["**/__pycache__/**","**/*.pyc"])
@app.function(image=image,volumes={**{"/sources/"+label:source for label,source in sources.items()},"/evidence":dest},cpu=2,memory=8192,timeout=86400,retries=0,max_containers=1,env={"AGENTROUTE_RESULTS":"/evidence","PYTHONPATH":"/paper/runner:/paper/study:/implementation"})
def collect():
    import traceback
    from collect_worker import run,stamp
    from common import OUT,save
    try:run(sources,dest)
    except BaseException:
        save(OUT/"checkpoints"/("collector-failure-"+stamp()+".json"),{"traceback":traceback.format_exc()})
        dest.commit()
        raise

