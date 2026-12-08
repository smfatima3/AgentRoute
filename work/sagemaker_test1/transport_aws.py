"""Execute the open transport cells from a dedicated notebook-side network namespace."""
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from study_peer_client import Peer

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"study"))
import physical_node as node

def main():
    peer=Peer()
    src=inspect.getsource(node.Session)
    header="{'Content-Type':'application/octet-stream'}"
    assert src.count(header)==1
    # Keep the authentication header outside the 128-byte receiver capture snapshot.
    scope=dict(vars(node),auth=peer.data)
    exec(src.replace(header,"{'Content-Type':'application/octet-stream','X-Study-Padding':'0'*96,'Authorization':auth}"),scope)
    node.Session=scope["Session"]
    out=Path("/evidence")
    bundle=json.loads((root/"study/transport_input.json").read_text())
    prior=[x for r in json.loads((root/"AWS_TRANSPORT_INVENTORY.json").read_text()) for x in r["ids"]]
    assert len(set(prior))==len(prior)==48
    tasks={r["task_id"]:r for r in bundle["tasks"]}
    assert len(tasks)==90 and set(prior)<=set(tasks)
    generation=str(time.time_ns())
    attempt=out/("attempt-"+generation)
    attempt.mkdir()
    url=peer.urls["8000"]
    def shape(mode):
        remote=peer.command("shape",mode=mode)
        tc=["tc","qdisc"]
        if mode=="ordinary":
            subprocess.run(tc+["del","dev","eth0","root"],capture_output=True)
        else:
            subprocess.run(tc+["replace","dev","eth0","root","netem","delay","25ms","rate","10mbit"],check=True)
        return {"receiver":remote,"sender":subprocess.check_output(tc+["show","dev","eth0"],text=True)}
    try:
        warm=attempt/"warmup.json"
        shape("ordinary")
        node.validate(url,warm)
        rows=[]
        for num,mode in enumerate(["ordinary","physical","ordinary"]):
            config=shape(mode)
            path=attempt/f"probe-{num}.json"
            node.validate(url,path)
            rows.append(dict(json.loads(path.read_text()),qdisc=config))
        added=1000*(rows[1]["rtt_median_s"]-(rows[0]["rtt_median_s"]+rows[2]["rtt_median_s"])/2)
        bw=rows[1]["upload_mbit_s_median"]
        valid=35<=added<=65 and 8.5<=bw<=11.5
        node.save(attempt/"validation.json",dict(rows=rows,added_ms=added,bandwidth_mbit_s=bw,passed=valid,peer=peer.ident))
        if not valid: raise ValueError(f"Frozen link tolerance failed: added {added:.1f} ms, upload {bw:.2f} Mbit/s")
        if sys.argv[1]=="calibrate": return
        for rep in range(3):
            batch=[r for r in tasks.values() if r["repetition"]==rep]
            random.Random(20261031+rep).shuffle(batch)
            for task in batch:
                tid=task["task_id"]
                receipt=out/("accepted-"+tid+".json")
                if tid in prior or receipt.exists(): continue
                mode="physical" if task["mode"]=="constrained" else "ordinary"
                config=shape(mode)
                rate=bundle["rates"][str(task["agents"])+"/"+task["mode"]][task["load"]]
                plan=dict(task=task,records=bundle["records"][task["method"]],url=url,rate=rate,agents=task["agents"],
                          steady_s=max(60,math.ceil(1000/rate)),warmup_s=10,scheduling_seed=20261031+rep)
                cap=peer.command("start_capture",task=tid)
                try: node.run(plan,attempt/tid)
                finally:
                    wire=peer.command("stop_capture",task=tid)
                    node.save(attempt/(tid+"-capture.json"),wire)
                metrics=json.loads((attempt/tid/"metrics.json").read_text())
                if metrics["scheduled"]<1000 or metrics["unfinished"] or wire["exit"]!=0 or wire["bytes"]<=24:
                    raise RuntimeError("Incomplete measurement "+tid)
                node.save(receipt,dict(task=tid,attempt=attempt.name,capture=wire,peer=peer.ident,qdisc=config,
                                      cohort="AWS test1 to Modal US-West",validation="validation.json"))
        node.save(out/"complete.json",dict(aws=len(list(out.glob("accepted-*.json"))),prior=len(prior)))
    except Exception as exc:
        node.save(attempt/"failure.json",dict(error=str(exc),type=type(exc).__name__))
        raise
    finally: shape("ordinary")

if __name__=="__main__": main()
