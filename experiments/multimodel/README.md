# Multi-model experiments

AgentRoute tests how selective peer exchange affects network traffic, deadline completion and reasoning quality. The evaluation spans Qwen3-1.7B, 8B and 14B. The six panels contain **4,003 primary observations**. A system run, a question and a repeated trial are different units. Each comparison uses its own denominator.

[Project overview](../../README.md) · [Paired comparisons](audit/supplementary-tables.md) · [Verification results](audit/verification.json) · [Implementation](implementation/agentroute)

| Panel | Recorded observations |
|---|---:|
| Live multi-agent workload | 540 |
| Distributed private-clue trials | 2,016 |
| Fault conditions | 180 |
| Independent repeats | 24 |
| Physical transport | 84 |
| Held-out evaluations | 1,159 |

The fixed held-out comparison uses 28 MMLU and 12 BIG-Bench Hard questions per model. The wider analysis includes overlapping questions. We score methods on their common questions and estimate token savings on pairs with both token counts. The 191 unobserved evaluations concern external baselines. Six low-load transport cases were outside the final scope.

### What the two-host test measured

Two hosts replayed recorded messages. A timely query finished delivery before the deadline. Receiver IP traffic includes protocol overhead. We paired methods by condition, repetition, cohort, sender allocation and receiver before comparing them.

| Agents | Link | Offered queries/s | Dense kB/query | AgentRoute kB/query | Traffic reduction | Matched pairs |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Ordinary | 32 | 28.16 | 25.35 | 10.0% | 2 |
| 4 | Constrained | 32 | 23.33 | 23.09 | 1.0% | 1 |
| 8 | Ordinary | 12 | 67.66 | 57.13 | 15.6% | 1 |
| 8 | Constrained | 12 | 42.48 | 42.21 | 0.6% | 1 |
| 16 | Ordinary | 12 | 180.57 | 139.71 | 22.6% | 1 |
| 16 | Constrained | 1 | 157.84 | 122.70 | 22.3% | 1 |

Each row describes high load for that team size and link. Rates differ across rows. Traffic is measured per offered query in decimal kilobytes. The [matched results](evidence/paper_tables.json) retain full precision. Use the live panel for model completion, latency and timely correctness.

### How to interpret the traces

The private-clue panel assigns facts to different workers. Each revision has a recorded set of senders. Access to both clue owners measures whether their reports could reach the worker. The report itself can still omit a clue. The analysis clusters the three trial seeds by question to estimate uncertainty. Removing reports from agents with matching answers can exclude facts that the recipient lacks.

The primary private-clue comparison covers two model sizes, seven policies, 48 questions and three seeds. A historical 1.7B panel adds 1,008 trials to the replay. The independent repeat check matched the selected answer in all 24 pairs.

## Reproduce the numerical results

Run these commands from this directory in a clean Python environment. The analysis uses the packaged observations and runs on CPU.

```sh
python -m pip install -r requirements-analysis.txt
python -B code/mechanism.py
python -B code/verify.py
python -B code/claims.py
python -B code/tables.py
python -B code/figures.py
python -B code/plot_exchange.py
```

The first script regenerates the [decision analysis](evidence/mechanism.json) and checks 12,096 recipient decisions across 3,024 trials. The next two check the [measurement totals](audit/verification.json) and [30 groups of numerical results](audit/claims.json). The final three build the tables, figures and project diagram.

The compressed evidence files use JSON Lines. The transport records contain packet-length histograms and capture digests. Rebuilding those histograms from network traffic with `export_observations.py` requires the original captures. The offline checks use the exported histograms.

See [statistical tables](evidence/paper_tables.json), [complete statistics](evidence/statistics.json), [matched comparisons](audit/supplementary-tables.md), [routing and voting implementations](implementation/agentroute), and [original source locations and hashes](audit/provenance.json).
