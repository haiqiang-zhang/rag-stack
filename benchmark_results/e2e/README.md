# end-to-end evaluation results and Pareto configurations

This directory is the self-contained public export of 22 end-to-end result CSVs and every corresponding Pareto algorithm/system configuration. The tables below provide a point-level index, and every configuration link resolves inside this tracked public directory.

## Coverage

| Dataset/group | Run | Result CSV | CSV rows | Indexed Pareto eval rows | Unique configs | Config root |
|---|---|---|---:|---:|---:|---|
| Dragonball | AX s43 | [baseline_dragonball_ax_s43_all_evaluations.csv](baseline_dragonball_ax_s43_all_evaluations.csv) | 11 | 11 | 11 | [`baseline_dragonball_ax_s43_pareto_config/`](baseline_dragonball_ax_s43_pareto_config/) |
| Dragonball | AX s44 | [baseline_dragonball_ax_s44_all_evaluations.csv](baseline_dragonball_ax_s44_all_evaluations.csv) | 10 | 10 | 10 | [`baseline_dragonball_ax_s44_pareto_config/`](baseline_dragonball_ax_s44_pareto_config/) |
| Dragonball | AX s45 | [baseline_dragonball_ax_s45_all_evaluations.csv](baseline_dragonball_ax_s45_all_evaluations.csv) | 8 | 8 | 8 | [`baseline_dragonball_ax_s45_pareto_config/`](baseline_dragonball_ax_s45_pareto_config/) |
| Dragonball | Greedy Forward s43 | [baseline_dragonball_greedy_forward_s43_all_evaluations.csv](baseline_dragonball_greedy_forward_s43_all_evaluations.csv) | 9 | 9 | 9 | [`baseline_dragonball_greedy_forward_s43_pareto_config/`](baseline_dragonball_greedy_forward_s43_pareto_config/) |
| Dragonball | Greedy Forward s44 | [baseline_dragonball_greedy_forward_s44_all_evaluations.csv](baseline_dragonball_greedy_forward_s44_all_evaluations.csv) | 6 | 6 | 6 | [`baseline_dragonball_greedy_forward_s44_pareto_config/`](baseline_dragonball_greedy_forward_s44_pareto_config/) |
| Dragonball | Greedy Forward s45 | [baseline_dragonball_greedy_forward_s45_all_evaluations.csv](baseline_dragonball_greedy_forward_s45_all_evaluations.csv) | 5 | 5 | 5 | [`baseline_dragonball_greedy_forward_s45_pareto_config/`](baseline_dragonball_greedy_forward_s45_pareto_config/) |
| Dragonball | SMAC s43 | [baseline_dragonball_smac_s43_all_evaluations.csv](baseline_dragonball_smac_s43_all_evaluations.csv) | 3 | 3 | 3 | [`baseline_dragonball_smac_s43_pareto_config/`](baseline_dragonball_smac_s43_pareto_config/) |
| Dragonball | SMAC s44 | [baseline_dragonball_smac_s44_all_evaluations.csv](baseline_dragonball_smac_s44_all_evaluations.csv) | 6 | 6 | 6 | [`baseline_dragonball_smac_s44_pareto_config/`](baseline_dragonball_smac_s44_pareto_config/) |
| Dragonball | SMAC s45 | [baseline_dragonball_smac_s45_all_evaluations.csv](baseline_dragonball_smac_s45_all_evaluations.csv) | 4 | 4 | 4 | [`baseline_dragonball_smac_s45_pareto_config/`](baseline_dragonball_smac_s45_pareto_config/) |
| MSMARCO | Greedy Forward s43 | [baseline_msmarco_greedy_forward_measured_s43__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s43__all_evaluations.csv) | 6 | 6 | 6 | [`baseline_msmarco_greedy_forward_measured_s43_pareto_config/`](baseline_msmarco_greedy_forward_measured_s43_pareto_config/) |
| MSMARCO | Greedy Forward s44 | [baseline_msmarco_greedy_forward_measured_s44__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s44__all_evaluations.csv) | 5 | 5 | 5 | [`baseline_msmarco_greedy_forward_measured_s44_pareto_config/`](baseline_msmarco_greedy_forward_measured_s44_pareto_config/) |
| MSMARCO | Greedy Forward s45 | [baseline_msmarco_greedy_forward_measured_s45__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s45__all_evaluations.csv) | 4 | 4 | 4 | [`baseline_msmarco_greedy_forward_measured_s45_pareto_config/`](baseline_msmarco_greedy_forward_measured_s45_pareto_config/) |
| MSMARCO | MixedGP s43 | [baseline_msmarco_mixedgp_measured_s43__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s43__all_evaluations.csv) | 7 | 7 | 7 | [`baseline_msmarco_mixedgp_measured_s43_pareto_config/`](baseline_msmarco_mixedgp_measured_s43_pareto_config/) |
| MSMARCO | MixedGP s44 | [baseline_msmarco_mixedgp_measured_s44__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s44__all_evaluations.csv) | 6 | 6 | 5 | [`baseline_msmarco_mixedgp_measured_s44_pareto_config/`](baseline_msmarco_mixedgp_measured_s44_pareto_config/) |
| MSMARCO | MixedGP s45 | [baseline_msmarco_mixedgp_measured_s45__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s45__all_evaluations.csv) | 11 | 11 | 5 | [`baseline_msmarco_mixedgp_measured_s45_pareto_config/`](baseline_msmarco_mixedgp_measured_s45_pareto_config/) |
| MSMARCO | SMAC s43 | [baseline_msmarco_smac_measured_s43__all_evaluations.csv](baseline_msmarco_smac_measured_s43__all_evaluations.csv) | 4 | 4 | 4 | [`baseline_msmarco_smac_measured_s43_pareto_config/`](baseline_msmarco_smac_measured_s43_pareto_config/) |
| MSMARCO | SMAC s44 | [baseline_msmarco_smac_measured_s44__all_evaluations.csv](baseline_msmarco_smac_measured_s44__all_evaluations.csv) | 3 | 3 | 3 | [`baseline_msmarco_smac_measured_s44_pareto_config/`](baseline_msmarco_smac_measured_s44_pareto_config/) |
| MSMARCO | SMAC s45 | [baseline_msmarco_smac_measured_s45__all_evaluations.csv](baseline_msmarco_smac_measured_s45__all_evaluations.csv) | 6 | 6 | 6 | [`baseline_msmarco_smac_measured_s45_pareto_config/`](baseline_msmarco_smac_measured_s45_pareto_config/) |
| RAG-Stack | Dragonball s43 | [rag_stack_dragonball_s43_measured.csv](rag_stack_dragonball_s43_measured.csv) | 13 | 11 | 11 | [`rag_stack_dragonball_s43_measured_pareto_config/`](rag_stack_dragonball_s43_measured_pareto_config/) |
| RAG-Stack | Dragonball s44 | [rag_stack_dragonball_s44_measured.csv](rag_stack_dragonball_s44_measured.csv) | 9 | 6 | 6 | [`rag_stack_dragonball_s44_measured_pareto_config/`](rag_stack_dragonball_s44_measured_pareto_config/) |
| RAG-Stack | Dragonball s45 | [rag_stack_dragonball_s45_measured.csv](rag_stack_dragonball_s45_measured.csv) | 8 | 4 | 4 | [`rag_stack_dragonball_s45_measured_pareto_config/`](rag_stack_dragonball_s45_measured_pareto_config/) |
| RAG-Stack | MSMARCO — all seeds, global frontier | [rag_stack_msmacro_all_seeds_measured.csv](rag_stack_msmacro_all_seeds_measured.csv) | 28 | 11 | 11 | [`rag_stack_msmacro_all_seeds_measured_pareto_config/`](rag_stack_msmacro_all_seeds_measured_pareto_config/) |

Total: **22 result CSVs**, **172 exported rows**, **146 indexed Pareto eval identities**, **139 unique algorithm/system configurations**, and **292 JSON files**.

## Dragonball baselines

### AX — seed 43

Source: [baseline_dragonball_ax_s43_all_evaluations.csv](baseline_dragonball_ax_s43_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0024` | 2.478283 | 0.614000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0024/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0024/system_config.json) |
| `eval_0028` | 94.899121 | 0.568000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0028/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0028/system_config.json) |
| `eval_0031` | 106.197816 | 0.545000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0031/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0031/system_config.json) |
| `eval_0022` | 110.003487 | 0.514000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0022/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0022/system_config.json) |
| `eval_0023` | 111.605489 | 0.489000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0023/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0023/system_config.json) |
| `eval_0034` | 138.274639 | 0.457000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0034/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0034/system_config.json) |
| `eval_0041` | 187.172042 | 0.396000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0041/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0041/system_config.json) |
| `eval_0045` | 209.646002 | 0.389000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0045/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0045/system_config.json) |
| `eval_0047` | 232.194903 | 0.355000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0047/system_config.json) |
| `eval_0038` | 245.649992 | 0.335000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0038/system_config.json) |
| `eval_0048` | 263.495938 | 0.245000 | [algo JSON](baseline_dragonball_ax_s43_pareto_config/eval_0048/algo_config.json) | [system JSON](baseline_dragonball_ax_s43_pareto_config/eval_0048/system_config.json) |

### AX — seed 44

Source: [baseline_dragonball_ax_s44_all_evaluations.csv](baseline_dragonball_ax_s44_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0048` | 0.394439 | 0.593750 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0048/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0048/system_config.json) |
| `eval_0045` | 0.769437 | 0.525000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0045/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0045/system_config.json) |
| `eval_0046` | 3.048072 | 0.490000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0046/system_config.json) |
| `eval_0009` | 3.513847 | 0.437000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0009/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0009/system_config.json) |
| `eval_0044` | 6.022162 | 0.406000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0044/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0044/system_config.json) |
| `eval_0049` | 103.032122 | 0.391000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0049/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0049/system_config.json) |
| `eval_0042` | 104.217058 | 0.297000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0042/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0042/system_config.json) |
| `eval_0032` | 133.292048 | 0.211000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0032/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0032/system_config.json) |
| `eval_0028` | 193.461531 | 0.190000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0028/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0028/system_config.json) |
| `eval_0039` | 201.886938 | 0.102000 | [algo JSON](baseline_dragonball_ax_s44_pareto_config/eval_0039/algo_config.json) | [system JSON](baseline_dragonball_ax_s44_pareto_config/eval_0039/system_config.json) |

### AX — seed 45

Source: [baseline_dragonball_ax_s45_all_evaluations.csv](baseline_dragonball_ax_s45_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0010` | 17.197541 | 0.552000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0010/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0010/system_config.json) |
| `eval_0011` | 56.180750 | 0.503000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0011/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0011/system_config.json) |
| `eval_0014` | 59.435920 | 0.486000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0014/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0014/system_config.json) |
| `eval_0022` | 62.220846 | 0.472000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0022/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0022/system_config.json) |
| `eval_0024` | 81.198549 | 0.462000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0024/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0024/system_config.json) |
| `eval_0046` | 109.535550 | 0.455000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0046/system_config.json) |
| `eval_0038` | 126.052808 | 0.382000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0038/system_config.json) |
| `eval_0040` | 134.437706 | 0.381000 | [algo JSON](baseline_dragonball_ax_s45_pareto_config/eval_0040/algo_config.json) | [system JSON](baseline_dragonball_ax_s45_pareto_config/eval_0040/system_config.json) |

### Greedy Forward — seed 43

Source: [baseline_dragonball_greedy_forward_s43_all_evaluations.csv](baseline_dragonball_greedy_forward_s43_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0024` | 44.256516 | 0.498000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0024/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0024/system_config.json) |
| `eval_0007` | 53.126978 | 0.406000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0007/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0007/system_config.json) |
| `eval_0012` | 53.393799 | 0.383000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0012/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0012/system_config.json) |
| `eval_0023` | 56.225723 | 0.339000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0023/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0023/system_config.json) |
| `eval_0006` | 58.214488 | 0.336000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0006/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0006/system_config.json) |
| `eval_0004` | 67.614886 | 0.279000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0004/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0004/system_config.json) |
| `eval_0003` | 103.378277 | 0.277000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0003/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0003/system_config.json) |
| `eval_0028` | 143.431990 | 0.257000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0028/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0028/system_config.json) |
| `eval_0025` | 266.092939 | 0.251000 | [algo JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0025/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s43_pareto_config/eval_0025/system_config.json) |

### Greedy Forward — seed 44

Source: [baseline_dragonball_greedy_forward_s44_all_evaluations.csv](baseline_dragonball_greedy_forward_s44_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0002` | 32.821154 | 0.310000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0002/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0002/system_config.json) |
| `eval_0003` | 33.655967 | 0.266000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0003/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0003/system_config.json) |
| `eval_0025` | 90.247811 | 0.258000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0025/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0025/system_config.json) |
| `eval_0026` | 93.665483 | 0.219000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0026/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0026/system_config.json) |
| `eval_0048` | 155.415481 | 0.149000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0048/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0048/system_config.json) |
| `eval_0049` | 163.845946 | 0.141000 | [algo JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0049/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s44_pareto_config/eval_0049/system_config.json) |

### Greedy Forward — seed 45

Source: [baseline_dragonball_greedy_forward_s45_all_evaluations.csv](baseline_dragonball_greedy_forward_s45_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0007` | 67.473524 | 0.369000 | [algo JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0007/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0007/system_config.json) |
| `eval_0002` | 70.627703 | 0.320000 | [algo JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0002/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0002/system_config.json) |
| `eval_0027` | 84.754191 | 0.299000 | [algo JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0027/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0027/system_config.json) |
| `eval_0025` | 145.970133 | 0.286000 | [algo JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0025/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0025/system_config.json) |
| `eval_0026` | 151.808694 | 0.259000 | [algo JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0026/algo_config.json) | [system JSON](baseline_dragonball_greedy_forward_s45_pareto_config/eval_0026/system_config.json) |

### SMAC — seed 43

Source: [baseline_dragonball_smac_s43_all_evaluations.csv](baseline_dragonball_smac_s43_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0038` | 57.901675 | 0.554000 | [algo JSON](baseline_dragonball_smac_s43_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_dragonball_smac_s43_pareto_config/eval_0038/system_config.json) |
| `eval_0047` | 97.893587 | 0.343000 | [algo JSON](baseline_dragonball_smac_s43_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_dragonball_smac_s43_pareto_config/eval_0047/system_config.json) |
| `eval_0042` | 99.316356 | 0.272000 | [algo JSON](baseline_dragonball_smac_s43_pareto_config/eval_0042/algo_config.json) | [system JSON](baseline_dragonball_smac_s43_pareto_config/eval_0042/system_config.json) |

### SMAC — seed 44

Source: [baseline_dragonball_smac_s44_all_evaluations.csv](baseline_dragonball_smac_s44_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0012` | 2.172211 | 0.543000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0012/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0012/system_config.json) |
| `eval_0033` | 2.900373 | 0.542000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0033/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0033/system_config.json) |
| `eval_0038` | 33.618330 | 0.428000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0038/system_config.json) |
| `eval_0046` | 42.668485 | 0.318000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0046/system_config.json) |
| `eval_0044` | 81.714924 | 0.239000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0044/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0044/system_config.json) |
| `eval_0045` | 98.795088 | 0.215000 | [algo JSON](baseline_dragonball_smac_s44_pareto_config/eval_0045/algo_config.json) | [system JSON](baseline_dragonball_smac_s44_pareto_config/eval_0045/system_config.json) |

### SMAC — seed 45

Source: [baseline_dragonball_smac_s45_all_evaluations.csv](baseline_dragonball_smac_s45_all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0006` | 1.427405 | 0.572000 | [algo JSON](baseline_dragonball_smac_s45_pareto_config/eval_0006/algo_config.json) | [system JSON](baseline_dragonball_smac_s45_pareto_config/eval_0006/system_config.json) |
| `eval_0009` | 37.962556 | 0.411000 | [algo JSON](baseline_dragonball_smac_s45_pareto_config/eval_0009/algo_config.json) | [system JSON](baseline_dragonball_smac_s45_pareto_config/eval_0009/system_config.json) |
| `eval_0039` | 72.446283 | 0.376000 | [algo JSON](baseline_dragonball_smac_s45_pareto_config/eval_0039/algo_config.json) | [system JSON](baseline_dragonball_smac_s45_pareto_config/eval_0039/system_config.json) |
| `eval_0016` | 107.959165 | 0.370000 | [algo JSON](baseline_dragonball_smac_s45_pareto_config/eval_0016/algo_config.json) | [system JSON](baseline_dragonball_smac_s45_pareto_config/eval_0016/system_config.json) |

## MSMARCO baselines

### Greedy Forward — seed 43

Source: [baseline_msmarco_greedy_forward_measured_s43__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s43__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0002` | 32.422153 | 0.452000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0002/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0002/system_config.json) |
| `eval_0009` | 33.724301 | 0.394000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0009/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0009/system_config.json) |
| `eval_0006` | 40.553139 | 0.378000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0006/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0006/system_config.json) |
| `eval_0000` | 40.920970 | 0.362000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0000/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0000/system_config.json) |
| `eval_0027` | 91.069467 | 0.344000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0027/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0027/system_config.json) |
| `eval_0048` | 155.977031 | 0.210000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0048/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s43_pareto_config/eval_0048/system_config.json) |

### Greedy Forward — seed 44

Source: [baseline_msmarco_greedy_forward_measured_s44__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s44__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0002` | 27.214979 | 0.447000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0002/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0002/system_config.json) |
| `eval_0006` | 39.806711 | 0.356000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0006/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0006/system_config.json) |
| `eval_0047` | 52.545915 | 0.280000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0047/system_config.json) |
| `eval_0046` | 109.162015 | 0.258000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0046/system_config.json) |
| `eval_0027` | 144.738905 | 0.242000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0027/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s44_pareto_config/eval_0027/system_config.json) |

### Greedy Forward — seed 45

Source: [baseline_msmarco_greedy_forward_measured_s45__all_evaluations.csv](baseline_msmarco_greedy_forward_measured_s45__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0008` | 41.262428 | 0.376000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0008/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0008/system_config.json) |
| `eval_0028` | 140.171326 | 0.307000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0028/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0028/system_config.json) |
| `eval_0026` | 174.086926 | 0.291000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0026/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0026/system_config.json) |
| `eval_0047` | 209.818303 | 0.195000 | [algo JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_msmarco_greedy_forward_measured_s45_pareto_config/eval_0047/system_config.json) |

### MixedGP — seed 43

Source: [baseline_msmarco_mixedgp_measured_s43__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s43__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0048` | 0.000000 | 0.575000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0048/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0048/system_config.json) |
| `eval_0046` | 3.022186 | 0.507000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0046/system_config.json) |
| `eval_0047` | 110.370091 | 0.494000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0047/system_config.json) |
| `eval_0029` | 116.550372 | 0.301000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0029/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0029/system_config.json) |
| `eval_0030` | 137.871918 | 0.296000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0030/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0030/system_config.json) |
| `eval_0038` | 150.718115 | 0.293000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0038/system_config.json) |
| `eval_0039` | 158.815271 | 0.246000 | [algo JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0039/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s43_pareto_config/eval_0039/system_config.json) |

### MixedGP — seed 44

Source: [baseline_msmarco_mixedgp_measured_s44__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s44__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0042` | 28.992634 | 0.470000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0042/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0042/system_config.json) |
| `eval_0047` | 28.992634 | 0.470000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0047/system_config.json) |
| `eval_0033` | 95.240912 | 0.324000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0033/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0033/system_config.json) |
| `eval_0041` | 145.485792 | 0.260000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0041/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0041/system_config.json) |
| `eval_0035` | 182.642802 | 0.200000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0035/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0035/system_config.json) |
| `eval_0049` | 250.923161 | 0.187000 | [algo JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0049/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s44_pareto_config/eval_0049/system_config.json) |

### MixedGP — seed 45

Source: [baseline_msmarco_mixedgp_measured_s45__all_evaluations.csv](baseline_msmarco_mixedgp_measured_s45__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0032` | 88.251742 | 0.506000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0032/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0032/system_config.json) |
| `eval_0038` | 88.251742 | 0.506000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0038/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0038/system_config.json) |
| `eval_0047` | 88.251742 | 0.506000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0047/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0047/system_config.json) |
| `eval_0042` | 90.050151 | 0.473000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0042/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0042/system_config.json) |
| `eval_0044` | 168.736189 | 0.449000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0044/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0044/system_config.json) |
| `eval_0045` | 168.736189 | 0.449000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0045/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0045/system_config.json) |
| `eval_0046` | 168.736189 | 0.449000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0046/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0046/system_config.json) |
| `eval_0040` | 171.755050 | 0.400000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0040/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0040/system_config.json) |
| `eval_0031` | 173.069947 | 0.331000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0031/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0031/system_config.json) |
| `eval_0043` | 173.069947 | 0.331000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0043/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0043/system_config.json) |
| `eval_0049` | 173.069947 | 0.331000 | [algo JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0049/algo_config.json) | [system JSON](baseline_msmarco_mixedgp_measured_s45_pareto_config/eval_0049/system_config.json) |

### SMAC — seed 43

Source: [baseline_msmarco_smac_measured_s43__all_evaluations.csv](baseline_msmarco_smac_measured_s43__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0051` | 106.600497 | 0.445000 | [algo JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0051/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0051/system_config.json) |
| `eval_0025` | 169.097775 | 0.168000 | [algo JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0025/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0025/system_config.json) |
| `eval_0039` | 207.350574 | 0.167000 | [algo JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0039/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0039/system_config.json) |
| `eval_0034` | 211.375976 | 0.149000 | [algo JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0034/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s43_pareto_config/eval_0034/system_config.json) |

### SMAC — seed 44

Source: [baseline_msmarco_smac_measured_s44__all_evaluations.csv](baseline_msmarco_smac_measured_s44__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0009` | 55.93184619057741 | 0.467000 | [algo JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0009/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0009/system_config.json) |
| `eval_0018` | 133.317815 | 0.295000 | [algo JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0018/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0018/system_config.json) |
| `eval_0020` | 191.130007 | 0.187000 | [algo JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0020/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s44_pareto_config/eval_0020/system_config.json) |

### SMAC — seed 45

Source: [baseline_msmarco_smac_measured_s45__all_evaluations.csv](baseline_msmarco_smac_measured_s45__all_evaluations.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0054` | 23.927448 | 0.484000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0054/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0054/system_config.json) |
| `eval_0017` | 33.210537 | 0.453000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0017/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0017/system_config.json) |
| `eval_0028` | 43.853953 | 0.388000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0028/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0028/system_config.json) |
| `eval_0023` | 44.337200 | 0.302000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0023/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0023/system_config.json) |
| `eval_0014` | 58.199409 | 0.290000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0014/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0014/system_config.json) |
| `eval_0039` | 67.153550 | 0.281000 | [algo JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0039/algo_config.json) | [system JSON](baseline_msmarco_smac_measured_s45_pareto_config/eval_0039/system_config.json) |

## RAG-Stack

### Dragonball — seed 43

Source: [rag_stack_dragonball_s43_measured.csv](rag_stack_dragonball_s43_measured.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0011` | 1.038883 | 0.704000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0011/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0011/system_config.json) |
| `eval_0016` | 29.758798 | 0.694000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0016/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0016/system_config.json) |
| `eval_0032` | 58.172311 | 0.597000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0032/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0032/system_config.json) |
| `eval_0017` | 94.522805 | 0.570000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0017/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0017/system_config.json) |
| `eval_0040` | 106.064558 | 0.513000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0040/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0040/system_config.json) |
| `eval_0042` | 135.834746 | 0.472000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0042/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0042/system_config.json) |
| `eval_0043` | 161.630356 | 0.455000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0043/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0043/system_config.json) |
| `eval_0050` | 191.510606 | 0.438000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0050/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0050/system_config.json) |
| `eval_0027` | 204.143927 | 0.326000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0027/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0027/system_config.json) |
| `eval_0039` | 211.483048 | 0.261000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0039/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0039/system_config.json) |
| `eval_0047` | 299.409252 | 0.239000 | [algo JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0047/algo_config.json) | [system JSON](rag_stack_dragonball_s43_measured_pareto_config/eval_0047/system_config.json) |

### Dragonball — seed 44

Source: [rag_stack_dragonball_s44_measured.csv](rag_stack_dragonball_s44_measured.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0044` | 27.203550 | 0.589000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0044/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0044/system_config.json) |
| `eval_0047` | 102.734080 | 0.488000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0047/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0047/system_config.json) |
| `eval_0029` | 171.558980 | 0.451000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0029/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0029/system_config.json) |
| `eval_0036` | 172.046965 | 0.432000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0036/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0036/system_config.json) |
| `eval_0040` | 188.931008 | 0.403000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0040/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0040/system_config.json) |
| `eval_0030` | 213.367733 | 0.297000 | [algo JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0030/algo_config.json) | [system JSON](rag_stack_dragonball_s44_measured_pareto_config/eval_0030/system_config.json) |

### Dragonball — seed 45

Source: [rag_stack_dragonball_s45_measured.csv](rag_stack_dragonball_s45_measured.csv)

| Eval ID(s) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `eval_0033` | 79.276613 | 0.560000 | [algo JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0033/algo_config.json) | [system JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0033/system_config.json) |
| `eval_0047` | 102.260529 | 0.495000 | [algo JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0047/algo_config.json) | [system JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0047/system_config.json) |
| `eval_0005` | 188.197601 | 0.390000 | [algo JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0005/algo_config.json) | [system JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0005/system_config.json) |
| `eval_0024` | 271.707621 | 0.264000 | [algo JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0024/algo_config.json) | [system JSON](rag_stack_dragonball_s45_measured_pareto_config/eval_0024/system_config.json) |

### MSMARCO — all seeds, global frontier

Source: [rag_stack_msmacro_all_seeds_measured.csv](rag_stack_msmacro_all_seeds_measured.csv)

| Identity/alias(es) | Performance (QPS) | Quality | Algorithm / pipeline config | System config |
|---|---:|---:|---|---|
| `s45/eval_0001` | 25.882639 | 0.597000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0001/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0001/system_config.json) |
| `s45/eval_0020` | 43.341598 | 0.579000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0020/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0020/system_config.json) |
| `s44/eval_0057` | 64.222954 | 0.556000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0057/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0057/system_config.json) |
| `s45/eval_0028` | 127.947830 | 0.530000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0028/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0028/system_config.json) |
| `s43/eval_0051` | 152.136229 | 0.460000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s43_eval_0051/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s43_eval_0051/system_config.json) |
| `s44/eval_0035` | 188.051585 | 0.453000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0035/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0035/system_config.json) |
| `s45/eval_0050` | 216.787863 | 0.438000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0050/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0050/system_config.json) |
| `s45/eval_0033` | 238.416947 | 0.424000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0033/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s45_eval_0033/system_config.json) |
| `s44/eval_0043` | 256.509862 | 0.419000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0043/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0043/system_config.json) |
| `s44/eval_0032` | 406.184563 | 0.415000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0032/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0032/system_config.json) |
| `s44/eval_0056` | 414.404787 | 0.411000 | [algo JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0056/algo_config.json) | [system JSON](rag_stack_msmacro_all_seeds_measured_pareto_config/s44_eval_0056/system_config.json) |
