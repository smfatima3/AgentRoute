# Multi-model experiments

The dataset covers 4,003 primary observations across six panels. Scripts and machine-readable results for the 1.7B, 8B and 14B model cohorts are provided here. Historical controls and the primary panels have separate denominators.

| Panel | Recorded observations |
|---|---:|
| Live multi-agent workload | 540 |
| Distributed private-clue trials | 2,016 |
| Fault conditions | 180 |
| Independent repeats | 24 |
| Physical transport | 84 |
| Held-out evaluations | 1,159 |

The held-out design included 191 additional evaluations without a recorded outcome. Six low-load transport cases were outside the final scope.

## Reproduce the numerical results

Run the following from this directory in a Python environment with the dependencies in requirements-analysis.txt.

```sh
python -m pip install -r requirements-analysis.txt
python -B code/mechanism.py
python -B code/verify.py
python -B code/claims.py
python -B code/tables.py
python -B code/figures.py
```

The verification script replays recorded decisions and checks the measurement counts, held-out scores, paired contrasts, packet-length histograms and repeats. The larger validation corpus includes historical private-clue trials and reproduces 12,096 recipient decisions across 3,024 trials. The compressed evidence files use JSON Lines. The transport records contain packet-length histograms and capture digests.

See [statistical tables](evidence/paper_tables.json), [complete statistics](evidence/statistics.json), [matched comparisons](audit/supplementary-tables.md), [routing and voting implementations](implementation/agentroute), and [original source locations and hashes](audit/provenance.json).
