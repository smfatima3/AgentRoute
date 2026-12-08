"""Create and verify an offline evidence archive for a stopped, partially completed run."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import uuid
import zipfile

from base_images import APP, BUNDLE, COHORT, COVERAGE_FILE, FINAL_EXPORT, LOCAL, RESOURCE_DIR, RESULTS_DIR
from export_evidence import assignments, evidence_cohorts, safe_path
from measurement_limit import admission_folder, digest, execution_plan, prior_run_checkpoints, read
from save_cutoff import file_hash
from submit import write


def pack():
    folder=RESULTS_DIR
    checkpoint=read(folder/COVERAGE_FILE)
    scope=execution_plan(LOCAL)
    limit=read(LOCAL/"MEASUREMENT_LIMIT.json")
    files={}
    def add(name,path,expected=None):
        path=Path(path)
        if name in files:
            prev,old_hash=files[name]
            if prev!=path or (expected and old_hash and old_hash!=expected):
                raise ValueError("Inconsistent references to "+name)
            expected=expected or old_hash
        files[name]=(path,expected)

    primary=set()
    refs=0
    for cohort in evidence_cohorts(scope):
        cohort_root=LOCAL/"evidence"/cohort
        add(f"evidence/{cohort}/export.json",cohort_root/"export.json")
        for label,(_,model,stages,references) in assignments(cohort).items():
            root=cohort_root/label
            for reference,groups in ((False,stages),(True,references)):
                for stage,keys in groups.items():
                    for key in keys:
                        unit=(stage,model,key)
                        if reference:refs+=1
                        elif unit in primary:raise ValueError("Repeated primary measurement")
                        else:primary.add(unit)
                        rel=f"runs/{model}/{stage}/accepted/{key}.json"
                        prefix=f"evidence/{cohort}/{label}/"
                        receipt=read(safe_path(root,rel))
                        if (receipt["stage"],receipt["model"],receipt["key"])!=unit or not receipt["files"]:
                            raise ValueError("Incorrect receipt identity")
                        add(prefix+rel,safe_path(root,rel))
                        for f in receipt["files"]:
                            p=safe_path(root,f["path"])
                            if p.stat().st_size!=f["bytes"]:raise ValueError("Incorrect raw size")
                            add(prefix+f["path"],p,f["sha256"])
    if len(primary)!=checkpoint["saved"]:
        raise ValueError("Archive receipt count does not match checkpoint")
    counts=Counter(stage for stage,_,_ in primary)
    if dict(counts)!={s:v["accepted"] for s,v in checkpoint["per_panel"].items()}:
        raise ValueError("Archive panel counts do not match checkpoint")
    def include_mirror(cohort, app_name, cutoff):
        inventory = read(cutoff / "mirrored-files.json")
        if inventory["errors"]:
            raise ValueError("Incomplete workspace mirror: "+cohort)
        for item in inventory["files"]:
            if not item["volume"].startswith(app_name+"-"):
                raise ValueError("Volume belongs to another run")
            label = item["volume"][len(app_name)+1:]
            rel = item["path"]
            path = safe_path(LOCAL / "evidence" / cohort / label, rel)
            add(f"evidence/{cohort}/{label}/{rel}", path, item["sha256"])
    include_mirror(COHORT, APP, folder)
    metadata = ("remaining-measurements.json","transport-journals.json",
                "resource-state.json","provider-cause.json","mirrored-files.json","volume-inventory.json")
    for name in (COVERAGE_FILE,*metadata):
        add(("verification/" if FINAL_EXPORT else "checkpoint/")+name,folder/name)
    if (folder/"statistics.json").is_file():
        analysis = read(folder/"statistics.json")
        if analysis["saved_primary"] != len(primary) or analysis["scope_sha256"] != digest(scope):
            raise ValueError("The statistics do not match the sealed experiment")
        add("report/statistics.json",folder/"statistics.json")
        add("report/RESULTS.md",folder/"RESULTS.md")
    for name, registry, snapshot in prior_run_checkpoints(LOCAL, scope):
        cutoff = LOCAL / "workspaces" / name / "cutoff"
        job = read(next((registry / "jobs").glob("*.json")))
        prefix = job["volume"].removesuffix("-"+job["label"])
        include_mirror(name, prefix, cutoff)
        for filename in ("checkpoint.json",*metadata,"archive.json"):
            add(f"campaign/history/{name}/{filename}",cutoff/filename)
        add(f"campaign/history/{name}/progress.json",snapshot)
    for name in ("PLAN.json","RESUME_PLAN.json","MEASUREMENT_LIMIT.json",limit["prior_keys"],limit["cutoff_keys"],
                 "cutoff/8B-quality-audit.json","cutoff/14B-quality-audit.json"):
        add("campaign/"+name,LOCAL/name)
    add("campaign/workspace-progress.json",admission_folder(LOCAL,scope)/"progress.json")
    if scope.name in ("remaining-measurements.json","worker-layout.json"):
        add("campaign/admitted-plan.json",scope)
        if scope.name == "worker-layout.json":
            layout=read(scope)
            add("campaign/remaining-at-launch.json",LOCAL/layout["source_manifest"],layout["source_manifest_sha256"])
        for filename in ("launch.json","handoff.json","app-ids.json"):
            add("campaign/"+filename,RESOURCE_DIR/filename)
        registry=admission_folder(LOCAL,scope)
        add("campaign/admissions/admission.json",registry/"admission.json")
        if (registry/"recovery-call.json").is_file():
            add("campaign/admissions/recovery-call.json",registry/"recovery-call.json")
        for subdir in ("jobs","recovery-history"):
            for record in (registry/subdir).glob("*.json"):
                add("campaign/admissions/"+subdir+"/"+record.name,record)
    for name in ("study","runner","inputs"):
        for p in (BUNDLE/name).rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":
                add("frozen/"+p.relative_to(BUNDLE).as_posix(),p)
    add("frozen/PACKAGE_SHA256.json",BUNDLE/"PACKAGE_SHA256.json")
    complete = len(primary) == checkpoint["target"]
    if complete:
        add("historical/prior_evidence.zip",BUNDLE/"prior_evidence.zip",read(BUNDLE/"PACKAGE_SHA256.json")["prior_evidence.zip"])
    for p in Path(__file__).resolve().parent.glob("*.py"):add("continuation/"+p.name,p)
    for p in (LOCAL/"runtime").glob("*"):
        if p.is_file():add("worker-runtime/"+p.name,p)
    for p in (LOCAL/"seeds").rglob("*"):
        if p.is_file():add("worker-seeds/"+p.relative_to(LOCAL/"seeds").as_posix(),p)

    dest=folder/(f"AgentRoute_{len(primary)}_final_results.zip" if FINAL_EXPORT else
                 f"AgentRoute_{len(primary)}_of_{checkpoint['target']}_checkpoint.zip")
    temp=folder/("."+uuid.uuid4().hex+".partial")
    if shutil.disk_usage(folder).free < sum(p.stat().st_size for p,_ in files.values())+128*1024**2:
        raise OSError("Insufficient free space for a verified archive")
    text=(f"AgentRoute measurement checkpoint\n\n{len(primary):,} of {checkpoint['target']:,} primary measurements "
          f"were saved. {checkpoint['remaining']} task IDs remain in checkpoint/remaining-measurements.json.\n"
          f"The archive also contains {refs} reference-only rows used for same-hardware repeat checks.\n"
          "The last workspace's interrupted attempts and receiver captures are under its evidence directory. "
          "Partial transport journals do not qualify as completed cases. Each cohort has a separate directory. "
          "Comparisons of systems timing should retain hardware, network and receiver identities.\n"
          "campaign/RESUME_PLAN.json specifies the original capped continuation. checkpoint/checkpoint.json "
          "gives current coverage. Network, GPU and local environment caches can be rebuilt. "
          + ("The earlier 1.7B evidence is in historical/prior_evidence.zip.\n" if complete else
             "The earlier 1.7B historical evidence archive is separate from this capped study.\n"))
    if FINAL_EXPORT:
        text=(f"AgentRoute final results\n\nThe archive contains {len(primary):,} unique primary measurements "
              f"and {refs} reference-only records. Start with report/RESULTS.md. Per-panel coverage is in "
              "verification/coverage.json. report/statistics.json contains the paired estimates and their "
              "sample sizes. The historical 1.7B results are in historical/prior_evidence.zip. "
              "SHA256.json records each included file's digest.\n")
    records={}
    try:
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as out:
            out.writestr("READ_ME.txt",text)
            for name,(path,expected) in sorted(files.items()):
                h=hashlib.sha256()
                with path.open("rb") as src,out.open(name,"w") as member:
                    for block in iter(lambda:src.read(1024**2),b""):
                        member.write(block);h.update(block)
                actual=h.hexdigest()
                if expected is not None and actual!=expected:raise ValueError("Digest mismatch for "+name)
                records[name]=actual
            out.writestr("SHA256.json",json.dumps(records,sort_keys=True))
        with zipfile.ZipFile(temp) as check:
            bad=check.testzip()
            if bad is not None:raise ValueError("Archive CRC error: "+bad)
        temp.replace(dest)
    finally:temp.unlink(missing_ok=True)
    info=dict(file=dest.name,bytes=dest.stat().st_size,sha256=file_hash(dest),
              primary=len(primary),reference_only=refs,files=len(records)+2,crc_verified=True,
              verified_utc=datetime.now(timezone.utc).isoformat())
    write(folder/"archive.json",info)
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    pack()
