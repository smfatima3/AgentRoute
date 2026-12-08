"""Read-only ownership of experiment units assigned to this worker."""
import os
from functools import lru_cache
from pathlib import Path
from common import read
@lru_cache()
def job():
    label=os.environ["AR_LABEL"]
    return read("/paper/inputs/L40S_PLAN.json")["jobs"][label]
@lru_cache()
def assigned(stage):
    spec=job()
    return frozenset(spec["targets"].get(stage,[])+spec["reference_only"].get(stage,[]))

