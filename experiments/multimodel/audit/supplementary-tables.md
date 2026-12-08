
# Supplementary comparisons
All differences are AgentRoute minus the comparison arm unless indicated. Positive token savings favor AgentRoute. Only jointly scored, observed comparisons are listed. Only paired, jointly metered questions enter token estimates. Baseline libraries are adapted to the common harness.

## Frozen comparison

|Model|Dataset|Comparator|Correct AR / other|Scored / metered pairs|Accuracy difference, pp [95% interval]|Adjusted p|Online tokens saved, % [95% interval]|
|---|---|---|---|---|---|---|---|
| 14B | BBH | dense | 2 / 2 | 12 / 12 | 0.0 [-30.6, 30.6] | 1.0000 | 10.7 [3.3, 15.8] |
| 14B | BBH | no_comm | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | -13.0 [-21.6, -3.6] |
| 14B | BBH | single | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | -604.3 [-922.7, -397.4] |
| 14B | BBH | selforg | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | 68.8 [57.1, 77.5] |
| 14B | MMLU | dense | 27 / 27 | 28 / 28 | 0.0 [-14.5, 14.5] | 1.0000 | 8.1 [-16.1, 19.9] |
| 14B | MMLU | no_comm | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | -19.4 [-34.8, -3.2] |
| 14B | MMLU | single | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | -604.2 [-782.4, -434.9] |
| 14B | MMLU | selforg | 27 / 28 | 28 / 28 | -3.6 [-20.7, 14.4] | 1.0000 | 70.7 [60.5, 79.0] |
| 8B | BBH | dense | 3 / 3 | 12 / 12 | 0.0 [-30.6, 30.6] | 1.0000 | 8.2 [2.9, 11.7] |
| 8B | BBH | no_comm | 3 / 3 | 12 / 12 | 0.0 [-30.6, 30.6] | 1.0000 | -19.3 [-32.8, -4.4] |
| 8B | BBH | single | 3 / 2 | 12 / 12 | 8.3 [-30.5, 42.7] | 1.0000 | -516.7 [-914.8, -285.8] |
| 8B | BBH | safesieve | 3 / 3 | 12 / 12 | 0.0 [-30.6, 30.6] | 1.0000 | 50.9 [28.9, 67.5] |
| 8B | BBH | selforg | 3 / 4 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | 72.0 [54.9, 82.6] |
| 8B | MMLU | dense | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | 13.6 [5.6, 21.8] |
| 8B | MMLU | no_comm | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | -26.4 [-42.9, -8.9] |
| 8B | MMLU | single | 27 / 25 | 28 / 28 | 7.1 [-13.9, 26.0] | 1.0000 | -781.8 [-979.8, -553.9] |
| 8B | MMLU | safesieve | 27 / 25 | 28 / 28 | 7.1 [-13.9, 26.0] | 1.0000 | 39.5 [21.1, 56.8] |
| 8B | MMLU | card | 9 / 7 | 9 / 9 | 22.2 [-36.6, 64.4] | 1.0000 | 34.8 [11.4, 68.7] |
| 8B | MMLU | selforg | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | 58.5 [50.2, 69.3] |

## Overlapping available-question sensitivity

|Model|Dataset|Comparator|Correct AR / other|Scored / metered pairs|Accuracy difference, pp [95% interval]|Adjusted p|Online tokens saved, % [95% interval]|
|---|---|---|---|---|---|---|---|
| 14B | BBH | dense | 4 / 4 | 17 / 17 | 0.0 [-22.7, 22.7] | 1.0000 | 15.0 [4.6, 21.7] |
| 14B | BBH | no_comm | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | -13.0 [-21.6, -3.6] |
| 14B | BBH | single | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | -604.3 [-922.7, -397.4] |
| 14B | BBH | selforg | 2 / 3 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | 68.8 [57.1, 77.5] |
| 14B | MMLU | dense | 85 / 86 | 100 / 100 | -1.0 [-6.2, 4.3] | 1.0000 | 2.7 [-7.3, 10.2] |
| 14B | MMLU | no_comm | 67 / 66 | 77 / 77 | 1.3 [-7.8, 10.1] | 1.0000 | -16.3 [-25.9, -7.0] |
| 14B | MMLU | single | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | -604.2 [-782.4, -434.9] |
| 14B | MMLU | selforg | 27 / 28 | 28 / 28 | -3.6 [-20.7, 14.4] | 1.0000 | 70.7 [60.5, 79.0] |
| 8B | BBH | dense | 12 / 11 | 50 / 50 | 2.0 [-8.4, 12.1] | 1.0000 | 11.6 [6.7, 16.8] |
| 8B | BBH | no_comm | 3 / 3 | 12 / 12 | 0.0 [-30.6, 30.6] | 1.0000 | -19.3 [-32.8, -4.4] |
| 8B | BBH | single | 3 / 2 | 12 / 12 | 8.3 [-30.5, 42.7] | 1.0000 | -516.7 [-914.8, -285.8] |
| 8B | BBH | safesieve | 12 / 13 | 48 / 48 | -2.1 [-12.6, 8.7] | 1.0000 | 54.7 [46.3, 62.4] |
| 8B | BBH | selforg | 3 / 4 | 12 / 12 | -8.3 [-42.7, 30.5] | 1.0000 | 72.0 [54.9, 82.6] |
| 8B | MMLU | dense | 87 / 85 | 100 / 100 | 2.0 [-4.1, 7.9] | 1.0000 | 10.2 [6.2, 14.3] |
| 8B | MMLU | no_comm | 53 / 51 | 60 / 60 | 3.3 [-6.8, 12.9] | 1.0000 | -20.9 [-32.0, -10.4] |
| 8B | MMLU | single | 27 / 25 | 28 / 28 | 7.1 [-13.9, 26.0] | 1.0000 | -781.8 [-979.8, -553.9] |
| 8B | MMLU | safesieve | 87 / 84 | 100 / 100 | 3.0 [-6.5, 12.1] | 1.0000 | 50.1 [42.0, 57.5] |
| 8B | MMLU | card | 9 / 7 | 9 / 9 | 22.2 [-36.6, 64.4] | 1.0000 | 34.8 [11.4, 68.7] |
| 8B | MMLU | selforg | 27 / 26 | 28 / 28 | 3.6 [-14.4, 20.7] | 1.0000 | 58.5 [50.2, 69.3] |

## Fixed-round private-clue comparisons

|Model|Comparator|Correct AR / other, each out of 144|Accuracy difference, pp [clustered 95% interval]|Holm p|AR / other mean tokens|
|---|---|---|---|---|---|
| 1.7B | dense | 47 / 41 | 4.2 [-2.8, 11.8] | 1.0000 | 1551.1 / 1624.4 |
| 1.7B | no_comm | 47 / 31 | 11.1 [-0.7, 23.6] | 0.6077 | 1551.1 / 1061.4 |
| 1.7B | random_matched | 47 / 42 | 3.5 [-6.2, 13.2] | 1.0000 | 1551.1 / 1458.4 |
| 1.7B | no_dissent_filter | 47 / 52 | -3.5 [-8.3, 0.7] | 1.0000 | 1551.1 / 1592.5 |
| 1.7B | no_grouping | 47 / 44 | 2.1 [-2.8, 6.9] | 1.0000 | 1551.1 / 1568.5 |
| 1.7B | centralized | 47 / 36 | 7.6 [-2.8, 18.8] | 1.0000 | 1551.1 / 1377.6 |
| 8B | dense | 57 / 67 | -6.9 [-16.0, 1.4] | 0.4737 | 2016.3 / 2284.8 |
| 8B | no_comm | 57 / 23 | 23.6 [9.7, 36.8] | 0.0102 | 2016.3 / 1457.0 |
| 8B | random_matched | 57 / 52 | 3.5 [-4.9, 11.8] | 0.8951 | 2016.3 / 2091.6 |
| 8B | no_dissent_filter | 57 / 74 | -11.8 [-18.1, -5.6] | 0.0102 | 2016.3 / 2135.1 |
| 8B | no_grouping | 57 / 62 | -3.5 [-10.4, 3.5] | 0.8951 | 2016.3 / 2141.0 |
| 8B | centralized | 57 / 40 | 11.8 [-0.0, 22.9] | 0.2784 | 2016.3 / 1876.4 |
| 14B | dense | 62 / 141 | -54.9 [-68.8, -41.0] | 0.0006 | 974.5 / 1196.3 |
| 14B | no_comm | 62 / 36 | 18.1 [2.1, 34.0] | 0.1680 | 974.5 / 905.9 |
| 14B | random_matched | 62 / 45 | 11.8 [-1.4, 24.3] | 0.2829 | 974.5 / 988.3 |
| 14B | no_dissent_filter | 62 / 74 | -8.3 [-16.7, -1.4] | 0.2829 | 974.5 / 1035.9 |
| 14B | no_grouping | 62 / 78 | -11.1 [-20.8, -2.8] | 0.1545 | 974.5 / 1015.8 |
| 14B | centralized | 62 / 48 | 9.7 [-6.2, 25.0] | 0.3003 | 974.5 / 1049.7 |

## Historical 1.7B shared-question component controls
Each contrast uses its own archived common-question subset. Direction below is control minus AgentRoute for accuracy. Paid aggregation and fixed rounds were deliberate controls in this cohort.

|Dataset|Control|Paired n|Accuracy difference, pp|Holm p as archived|
|---|---|---|---|---|
| mmlu | dense_paid | 20 | +5.0 | 1.0000 |
| mmlu | route_paid | 20 | -5.0 | 1.0000 |
| mmlu | dense_fixed | 20 | +5.0 | 1.0000 |
| mmlu | random_fixed | 20 | +5.0 | 1.0000 |
| mmlu | route_fixed | 20 | +5.0 | 1.0000 |
| mmlu | toggle_filter | 20 | +5.0 | 1.0000 |
| mmlu | self_consistency | 20 | -10.0 | 1.0000 |
| mmlu | selforg_original | 20 | -10.0 | 1.0000 |
| mmlu | remove_answer_grouping | 20 | +0.0 | 1.0000 |
| mmlu | remove_representative_rank | 20 | +10.0 | 1.0000 |
| mmlu | remove_vote_summary | 20 | +0.0 | 1.0000 |

## Live, transport and fault contrasts
The systems.paired array in evidence/statistics.json gives sender-matched repetitions, each signed difference, its mean and the exploratory sign-flip test where three values exist. Systems.cells retains every accepted cell, including unmatched allocations.
