# AgentRoute A100 paper experiments

Extract the complete ZIP into a persistent directory on the Linux A100 host. Open **AgentRoute_A100.ipynb** in JupyterLab from the extracted folder. Run the configuration, setup and launch cells. The controller survives closing the browser while the host stays running. The final cell produces a downloadable, checksum-verified results ZIP, including partial results when a stage fails.

## What runs

| Evidence | A100 campaign |
|---|---|
| Physical transport | 90 frozen payload replays, three repetitions, ordinary and constrained paths, independent of model inference. Includes calibration, a per-request journal, raw events, receiver PCAP and SHA-256 for each accepted case. |
| E4 fault testing | 60 cells per model for Qwen3-1.7B, 8B and 14B. Dense and AgentRoute, five fault conditions, two link modes and three repetitions. |
| E1/E2 live load and agent scaling | 270 cells for each new model. Four, eight and sixteen logical agents share one A100. |
| E3 private-information quality | 1,008 evaluations for each new model. Retains the seven original policies/ablations, seeds, prompts, completions, votes and token counts. |
| E5 reproducibility | Twelve new repeats per new model with deliberate process exit after the first two. Resumes and compares with that model's own E3 records. |
| Held-out MMLU and BBH | 1,540 study conditions for each new model. Includes the original baseline adaptations, seed tests, routing and aggregation controls. SafeSieve, CARD and AgentNet fit on frozen MMLU training rows for each model. Fit costs are recorded separately. |

The last reported six same-region AWS cases have no exported raw evidence here. The new network cohort starts at zero. The included historical archive preserves the 270 earlier live cells, 1,008 private records, four earlier fault cells, 12 earlier E5 repeats, 48 earlier transport cases with captures, and the archived MMLU/BBH results. Keep these cohorts separate for inference. Only E4 on the base model runs anew by default. The two larger models use the same A100 design. Hardware and network differences limit comparisons to the historical base model. Physical replay uses the original traces from the earlier BBH panel. Live E1/E2/E4 transmit each model's own generated messages.

## A100 host

Use x86-64 Linux, a Python 3.12 Jupyter kernel with venv and pip, git, OpenSSH client, an A100 exposed to CUDA, and persistent writable storage. The GPU and baseline-client Python environments are separate. Installation needs access to PyPI, the PyTorch CPU wheel index, and Hugging Face checkpoint downloads. Weights and Python environments are installed separately from the ZIP. Budget for about 48 GB of BF16 weights across the three models, in addition to environments, model caches, raw output, captures and export scratch space. Use the A100 exclusively during timing. The runner records the observed device memory, model revision, and package versions. Select a single GPU using the configuration cell. Change results directories when changing source or hardware.

## Physical peer

Use a **second, physically distinct Linux host** reachable from the notebook by SSH and direct TCP. A small x86-64 CPU VM in the same region is sufficient. Verify the SSH host key and configure a working SSH alias/key on the A100 machine. The remote login needs a working Docker Engine, bash, openssl, tar and iproute2. It needs permission to run the `tc` command through passwordless sudo for the study container's host-side veth, or an existing root login. The kernel needs netem and veth support. Restrict inbound TCP 18443 to the sender's address. The notebook creates the receiver container and session credentials. The receiver uses HTTPS with a pinned, per-study certificate. Credentials and SSH keys stay outside the export.

Set the SSH alias, routable receiver IPv4, and actual site/region labels in the notebook. To use separate receiver hosts per repetition, fill the three-entry receiver list. A single receiver runs all repetitions on the same path, which limits generalization to independent deployments. Each model's cells retain the receiver identity. The new transport setup shapes both directions of the dedicated receiver veth, adding 25 ms per direction at 10 Mbit/s. The original sender/receiver placement differed. Each recording session requires a measured 35–65 ms RTT increment and 8.5–11.5 Mbit/s upload. E4/live constrain receiver egress by 50 ms at 10 Mbit/s. The control path uses SSH. Run one network campaign on a receiver at a time. The private-task quality, held-out and repeat panels can run first on the GPU while arranging a peer.

## Progress, restart and export

The controller commits receipts only after a completed experiment unit has written its raw evidence. Every 20 minutes it writes coverage under `results/checkpoints/`. Set **BACKUP_DIR** to a separately mounted persistent location to mirror evidence incrementally. A second directory on an ephemeral GPU disk shares its failure risk. Downloads and environments can be rebuilt. For recovery, keep the original package, and copy the backed-up results tree into the configured results directory before relaunching with the same settings. Incomplete attempts keep their own logs and journals. Successful receipts are skipped.

Progress, Wait and Export can be rerun independently. To export partial results after an interrupted host session, run Configuration, then the final cell after the old controller has exited. The last cell includes the notebook source, runner, frozen plans, historical archive, raw results, failed attempts, captures, fit state, statistics and per-file hashes. Look first at `results/report/RESULTS.md` and `coverage.json`. An export can be marked partial with useful results. A completed matrix establishes measurement coverage. Read paired estimates and per-repetition outcomes before making accuracy, efficiency or congestion claims.

Historical source checkouts embedded as Git objects retain the upstream authors' licenses. The full package and archives are intended for the study team. Managed GPU environments that have no SSH access to a separate peer can run the inference-only panels. A loopback replay cannot answer the physical-link question.
