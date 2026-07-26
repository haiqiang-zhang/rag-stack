# Benchmark results

| Experiment | Data |
| --- | --- |
| End-to-end optimization | [Pareto results and replay configurations](e2e/README.md) for MS MARCO and RAGEval. [DragonBall fully symmetric baseline](e2e/baseline_dragonball_fully_symmetric_all_evaluations_validated_quality_20261102.csv) with all 150 evaluations. |
| Held-out evaluation | Quality and throughput on 100 held-out queries per dataset. [MS MARCO](e2e_opti_test_dataset/msmarco.csv) · [RAGEval](e2e_opti_test_dataset/rageval.csv) |
| Optimizer ablation | [Optimizer runs by method and seed](optimizer_ablation/). [msmarco_component_level_ablation.csv](optimizer_ablation/msmarco_component_level_ablation.csv) reports normalized hypervolume for full RAG-PE and five component ablations on MS MARCO (mean ± SD over seeds 43–45). Individual seed results are in [msmarco_component_level_ablation_per_seed.csv](optimizer_ablation/msmarco_component_level_ablation_per_seed.csv). |
| Query distribution | [Quality and throughput on eight DragonBall workloads](query_distribution/query_distribution.csv), grouped by question type or number of key points. |
| System transfer | [Calibrated and uncalibrated transfer results, with 20- and 50-evaluation baselines](system_transfer/). |
| Cost model accuracy | [RAG-CM predictions and measurements](cm_accuracy/) for end-to-end serving on SysA and SysB and for HNSW and IVF retrieval. |
| Pipeline characterization | [Configuration selection and cross-stage interactions](characterization/). |
