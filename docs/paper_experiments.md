---
title: Paper Experiments
has_children: true
nav_order: 4
---

# Paper experiments

The [benchmark results index][repo-results] links the paper's end-to-end results, held-out evaluations, optimizer ablations, query distributions, system transfer, cost-model accuracy and pipeline characterization.

## End-to-end baselines with deployment presets

On RAGEval and MS MARCO, GP+LogNEHVI, SMAC and Greedy-Forward jointly search the RAG pipeline and two system choices. Each trial selects one of eight expert deployment presets and one of six request/decode batch pairs on SysA. Their [per-dataset, per-seed configurations][repo-baselines] specify `system_space_owner: optimizer`, `deployment_preset` and `batch_preset`. The evaluator measures throughput on the selected deployment. RAG-Stack's own optimizer uses RAG-CM to select the deployment for each pipeline candidate.

For example, [prepare the RAGEval inputs](#prepare-the-inputs), then run GP+LogNEHVI with seed 43 from the repository root.

```bash
python -m rag_stack optimize \
    --config configs/baselines/sgs_h100x4_dragonball_mixedgp_measured_s43.yaml \
    --qa-data datasets/dragonball/qa_en_original_paper_100.parquet
```

## RAGEval fully symmetric baseline

This experiment gives GP+LogNEHVI direct control over the deployment as well as the RAG pipeline. The optimizer chooses per-stage GPU counts, parallelism, placement boundaries, physical device order and batching. Ax checks structural constraints before issuing a trial. The static evaluator then measures throughput on the selected deployment and scores answer correctness. The published full-space run used three seeds (43, 44, 45), with 50 evaluation attempts per seed.

### Prepare the inputs

From the repository root, activate the GPU environment from the [installation instructions](https://github.com/haiqiang-zhang/rag-stack#installation), including the pinned RAGO and static evaluator submodules. The [experiment configuration][repo-config] targets a single EPYC 9124 server with four H100 GPUs in two NVLink pairs. The GP runs on CPU. GPU memory, topology and model availability affect the measured outcome.

Run the converter from the repository root to prepare the original optimization questions and corpus.

```bash
python datasets/dragonball/convert_dragonball_to_parquet.py --paper-optimization
```

This creates `datasets/dragonball/qa_en_original_paper_100.parquet` (100 questions, original IDs and order) and `datasets/dragonball/raw_corpus_en.parquet` (108 documents). The question IDs come from the fixed optimization split. The held-out test split is a separate dataset.

Provide access to the model weights listed in the YAML, including Qwen2.5 Instruct (1.5B to 14B), embedding models, rerankers and the compressor. The evaluator creates or reuses FAISS indexes as needed. Set `DEEPSEEK_API_KEY` in the run environment for the configured answer-correctness judge. The historical run used locally cached weights and indexes. With warm model caches, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` to use them offline. The judge needs network access. See [model and index cache locations](user_guide.md#cache-directories).

### Run the three seeds

Use a separate project for each seed. These settings reproduce the measurement time limits and CPU threading used in the paper run. The GPU isolation check waits for idle devices before a trial and rejects a measurement if another process uses the GPUs during the run.

```bash
export OMP_NUM_THREADS=32 TOKENIZERS_PARALLELISM=false
export RAG_STACK_MEASURED_GPU_ISOLATION=1
export RAG_STACK_WARMUP_ABORT_DEADLINE_S=1200 RAG_STACK_WARMUP_WALL_CAP_S=1200
export RAG_STACK_MEASURED_WALL_CAP_S=600
mkdir -p tmp_outputs/fully_symmetric
```

To use the optional GPU reservation process across runs, start it as described below before the loop. On an allocated four-GPU host the isolation check also works on its own.

```bash
for seed in 43 44 45; do
    config="tmp_outputs/fully_symmetric/dragonball_s${seed}.yaml"
    sed "s/^    seed: 43$/    seed: ${seed}/" configs/paper/dragonball_fully_symmetric.yaml > "$config"
    python -m rag_stack optimize --config "$config" \
        --project-dir "tmp_outputs/fully_symmetric/s${seed}" || break
done
```

`global.max_evaluations: 50` caps the number of attempted evaluations, including initialization, invalid configurations and reused observations. A retry of the same candidate retains its evaluation ID. The Sobol initialization target is 10. In native mode, the configuration Ax selects is the one executed and associated with its observation. Each resolved deployment is recorded in `deployment_contract.json`. See [Native Ax deployment search](native_system_space.md) for the search coordinates and constraints.

### Resume and read the results

To continue seed 43 after interruption, use its existing project directory in the same run environment.

```bash
python -m rag_stack optimize --project-dir tmp_outputs/fully_symmetric/s43
```

The controller checks the frozen configuration, optimizer proposal checkpoint and evaluation ledger before continuing the pending batch. Keep these files together when moving a project. Each seed writes `all_evaluations.csv` and `summary.json` under its project directory. The [published CSV][repo-csv] contains 150 attempts, including one marked `INVALID`. Two quality scores were corrected after the run. The `_as_run` columns preserve the original scores for comparison.

### Optional GPU reservation

The paper run used a helper that holds a small allocation on each GPU between trials. Other processes can still use the devices, and the isolation check continues to detect them. From the repository root, start the helper in a separate terminal with the same environment.

```bash
mkdir -p tmp_outputs/fully_symmetric
cat > tmp_outputs/fully_symmetric/projects.json <<'JSON'
{"cases": [
  {"id": "s43", "project": "tmp_outputs/fully_symmetric/s43"},
  {"id": "s44", "project": "tmp_outputs/fully_symmetric/s44"},
  {"id": "s45", "project": "tmp_outputs/fully_symmetric/s45"}
]}
JSON
python -m rag_stack.gpu_reservation \
    --manifest tmp_outputs/fully_symmetric/projects.json \
    --state "$PWD/tmp_outputs/fully_symmetric/gpu_reservation.json" \
    --case s43 --case s44 --case s45
```

In the optimizer terminal, export the state file before launching or resuming.

```bash
export RAG_STACK_GPU_RESERVATION_FILE="$PWD/tmp_outputs/fully_symmetric/gpu_reservation.json"
```

The default allocation is 64 MiB per GPU. The helper releases it when all three projects report completion at 50 evaluations, or when you interrupt the helper with Ctrl-C.

[repo-baselines]: ../configs/baselines
[repo-results]: ../benchmark_results/README.md
[repo-config]: ../configs/paper/dragonball_fully_symmetric.yaml
[repo-csv]: ../benchmark_results/e2e/baseline_dragonball_fully_symmetric_all_evaluations_validated_quality_20261102.csv
