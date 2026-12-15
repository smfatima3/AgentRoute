# AgentRoute

**Which messages should an LLM agent read before it revises an answer?** AgentRoute uses the answers agents have already produced to select a small set of peer reports for each recipient. Routing and final voting run locally, with no extra model call for either step.

[Explore the experiments](experiments/multimodel/README.md) · [Inspect the router](experiments/multimodel/implementation/agentroute/evidence_policy.py) · [Compare methods](experiments/multimodel/audit/supplementary-tables.md) · [Download the data](https://github.com/smfatima3/AgentRoute/releases)

![Observed four-agent exchange. Dense communication sent 12 reports. AgentRoute sent four.](experiments/multimodel/audit/peer-exchange.png)

*One recorded Qwen3-14B trial, question 0 and seed 17. Each arrow represents one report delivered to a peer. Both teams answered correctly in this trial.* [Trace](experiments/multimodel/evidence/mechanism.json) · [Plot code](experiments/multimodel/code/plot_exchange.py)

## When does sending less help?

In two-host replay, AgentRoute reduced receiver IP bytes per offered query in **all six matched high-load settings**. The effect on deadlines depended on the link and team size. On the constrained link, eight agents delivered **32.6% more queries on time** than dense exchange. At sixteen agents, even a 22.3% reduction in traffic left both policies above the deadline.

| Agents | Offered queries/s | Dense on time/s | AgentRoute on time/s | Change in on-time rate |
|---:|---:|---:|---:|---:|
| 4 | 32 | 28.27 | **30.10** | **+6.5%** |
| 8 | 12 | 5.33 | **7.07** | **+32.6%** |
| 16 | 1 | 0 | 0 | Both zero |

These are descriptive measurements from one matched pair per constrained setting. Relative changes use unrounded rates. The ordinary link had one or two matched pairs per setting and equal on-time rates under both policies. The transport tests replayed recorded traffic between two hosts. Separate live tests measured model responses. [System measurements](experiments/multimodel/evidence/paper_tables.json) · [Offered loads](experiments/multimodel/audit/provenance.json)

## What happens to reasoning quality?

**Shared questions.** On the fixed 28-question MMLU panel, Qwen3-8B answered 27 correctly with AgentRoute and 26 with dense exchange while using **13.6% fewer online tokens** (95% bootstrap interval 5.6% to 21.8%). On an overlapping 100-question MMLU analysis, the corresponding counts were 87 and 85, with 10.2% fewer tokens (6.2% to 14.3%). The question sets overlap, so the second estimate is a sensitivity check.

**Distributed clues.** Two agents can choose the same answer while holding different facts. On 48 private-clue questions at three seeds, Qwen3-14B answered 62/144 correctly with AgentRoute and 141/144 with dense exchange. The difference was −54.9 percentage points (95% question-clustered interval −68.8 to −41.0). The route replay identified where information disappeared. Agreement excluded 436 of 511 omitted clue-owner reports. Grouping accounted for the other 75.

In all 16 trials where AgentRoute started with a correct candidate and finished wrong, the correct answer still had a vote. A wrong answer received more votes each time. A different tie-breaker alone would have recovered none of those trials. [Decision traces](experiments/multimodel/evidence/mechanism.json) · [Paired results](experiments/multimodel/audit/supplementary-tables.md)

## How the router works

1. Each worker answers independently. The router parses each answer and compares it with the recipient’s current choice.
2. It drops reports with a matching parsed answer. For each other answer it retains one representative, preferring a report with supporting text. Unparsed answers stay separate by sender.
3. It orders representatives by sender, applies the configured limit and delivers those reports for revision.
4. Each worker contributes its latest valid answer. The local plurality vote resolves ties by initial support and then worker order.

For a team of **N** agents, a dense round sends **N(N−1)** peer reports. With a limit of **k** per recipient, AgentRoute sends at most **N × min(k, N−1)**. The selector can still inspect every candidate. Report size, link capacity and inference time determine how much the delivery reduction helps.

## Reproduce the results on a CPU

The repository includes **4,003 primary observations** across live workloads, held-out reasoning, private clues, fault tests, repeat trials and physical transport. The reproducibility checks also use historical controls. They replay 12,096 recipient decisions from 3,024 trials.

From the repository root in a clean Python environment, run

```bash
cd experiments/multimodel
python -m pip install -r requirements-analysis.txt
python -B code/mechanism.py
python -B code/verify.py
python -B code/claims.py
```

The [experiment guide](experiments/multimodel/README.md) documents the denominators, verification outputs, tables and figures. The [baseline revisions](experiments/multimodel/implementation/upstream.json) identify the SafeSieve, CARD, SelfOrg and AgentNet sources adapted to the shared evaluation harness.

<details>
<summary>Earlier Qwen3-1.7B comparison on MMLU and BBH</summary>

The November evaluation used 100 MMLU and 50 BBH questions. Its 1,540 method, question and seed records include controls and ablations. The table gives the primary comparison. These historical counts have their own denominators.

| Method | MMLU correct / 100 | MMLU mean tokens | BBH correct / 50 | BBH mean tokens |
|---|---:|---:|---:|---:|
| AgentRoute | 63 | 2,726.8 | 11 | 3,112.1 |
| Dense | 63 | 2,976.7 | 12 | 3,567.4 |
| No communication | 64 | 2,344.6 | 10 | 2,334.4 |
| Single agent | 58 | 354.2 | 9 | 346.4 |
| SafeSieve | 62 | 5,302.3 | 11 | 4,325.9 |
| CARD | 61 | 5,199.9 | 10 | 4,242.8 |
| SelfOrg | 60 | 7,933.8 | 8 | 6,000.1 |
| AgentNet | 76 | 5,215.4 | 9 | 4,991.5 |

### What the results support

- AgentRoute uses **8.4% fewer online tokens than dense on MMLU** and **12.8% fewer on BBH**. Paired bootstrap 95% intervals are 4.9–11.5% and 9.2–16.4%, respectively.
- AgentRoute uses **16.3% more tokens than no communication on MMLU** and **33.3% more on BBH**. A general token-efficiency advantage is therefore not established.
- MMLU accuracy is 63% for AgentRoute and 76% for AgentNet; the paired exact McNemar comparison remains significant after Holm correction (p = 0.01645). Lower token use does not establish equal accuracy.
- The prespecified two-percentage-point noninferiority screen is inconclusive. These small selected panels do not establish population-level accuracy preservation.
- A correct initial candidate disappeared in the final AgentRoute answer on 11/74 eligible MMLU questions and 1/12 eligible BBH questions. This is descriptive evidence, not proof that aggregation alone caused those losses.

See [the quality report](results/quality/QUALITY_REPORT.md), [complete statistics](results/quality/QUALITY_STATISTICS.json), [question-level results](results/quality/QUESTION_RESULTS.csv), and [offline rescoring audit](results/quality/INDEPENDENT_RESCORE.json). All 1,540 stored outcomes matched the frozen scorer on recomputation.

[November data release](https://github.com/smfatima3/AgentRoute/releases/tag/evidence-2026-11-02) · [Archive checksums](data/RELEASE_ASSETS.json) · [Historical analysis](work/agentroute_v12/analyze_closed_quality.py)

</details>

## Reuse

The [source manifest](experiments/multimodel/audit/provenance.json) records the model revisions, benchmark snapshots and implementation hashes. Third-party implementations, benchmark material and model artifacts remain subject to their respective terms. See the [historical redaction record](data/PUBLIC_REDACTIONS.json).
