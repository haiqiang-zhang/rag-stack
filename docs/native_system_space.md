---
title: Native Ax system design space
parent: Paper Experiments
nav_order: 1
---

# Native Ax system design space

The fully symmetric baseline uses native Ax constraints to search the full
deployment space. GP+LogNEHVI selects GPU counts, pipeline parallelism,
placement boundaries, device order and batching alongside algorithm choices.
See the [paper experiment guide](paper_experiments.md#rageval-fully-symmetric-baseline)
for the run configuration and commands.

## Configuration

This fragment extends a configuration with a `static_gt` pipeline, dataset,
quality metrics, and algorithm choices:

```yaml
global:
  eval_backend: static_gt
  n_iterations: 50
  max_evaluations: 50

system:
  performance_source: measured
  system_space_owner: optimizer
  parameter_encoding: native_semantic_v1
  cm_search_space:
    placement_policy: [collocated, disaggregated]
    min_num_gpus: 1
    max_num_gpus: 4
    max_num_gpus_per_stage: 4
    gpus_per_server: 4
    max_batch_size_request: 128
    no_microbatching: true
  system_design_space:
    deployment_space: full
    deployment_encoding: native
    available_gpus: [cuda:0, cuda:1, cuda:2, cuda:3]
    batch_size_request: [1, 2, 4, 8, 16, 32, 64, 128]
    batch_size_decode: [1, 2, 4, 8, 16, 32, 64, 128, 256]
    dynamic_batch_timeout_s: [0.002, 0.01, 0.05]
    vllm_kv_cache_dtype: auto

optimizer:
  type: ax_qnehvi_mixedgp
  params:
    seed: 43
    n_both_init: 10
    num_restarts: 20
    raw_samples: 1024
    max_tries: 65536
    use_gpu: false
```

`use_gpu: false` applies to GP fitting and acquisition computation. Executing
the measured evaluator still runs GPU models. Reading configurations and
checking structural constraints does not require GPU execution.

For the curated arm, retain the same `parameter_encoding`, optimizer, hardware
bounds, datasets, and evaluator settings. Replace the full-space
fields with the existing `deployment_preset` and `batch_preset` choices and
their deployment definitions. The full example searches batching timeouts of
2, 10, and 50 ms; the curated reference retains its fixed 2 ms setting.
Request/decode ceilings agree, while their candidate sets can differ. See the [paper experiment instructions](paper_experiments.md) for the measured DragonBall configuration and launch commands.

## Coordinates presented to the GP

The configuration compiler creates the following system parameters from the
declared pipeline:

| Coordinate | Meaning | Values in the four-GPU domain |
| --- | --- | --- |
| `num_gpus_<stage>` | GPUs requested by a performance stage | `1, 2, 4`; also `0` for an optional stage |
| `pipeline_parallel_<stage>` | PP width for an LLM prefill or decode role | `1, 2, 4`; also `0` when disabled |
| `cut_after_<stage>` | Start a separate resource group after this stage | `0, 1` |
| `device_order` | Ordered physical GPU names used to assign groups | Topology-distinct ordered device lists |
| `batch_size_request` | Maximum admitted request batch | The declared finite grid |
| `batch_size_decode` | Decode capacity | The declared finite grid, subject to `decode >= request` |
| `dynamic_batch_timeout_s` | Shared batching wait for non-vLLM stages, in seconds | `0.002, 0.01, 0.05` in the full example |

A list-valued timeout is an independent ordered numeric Ax parameter. Its
selected scalar is passed unchanged to the runtime batching scheduler. A
scalar fixes the timeout and contributes no optimizer parameter. The timeout
does not change deployment feasibility. With 44 legal request/decode pairs
and three timeout choices, the full example has 132 batching combinations
before GPU allocation, parallelism, and placement are considered.

These are separate coordinates with joint constraints. Disabled stages have
zero GPU and PP values, and boundaries after disabled stages have value zero.
The pipeline's component selection determines activity; system parameters
cannot independently enable a missing component. CPU vector search requires
no GPU allocation.

CPU retrieval has one optimizer boundary coordinate:
`cut_after_semantic_retrieval_vectorsearch`. Under RAGO's supported partitions,
the physical cuts immediately before and after CPU retrieval are always equal.
The compiler therefore omits the redundant `cut_after_semantic_retrieval_encode`
coordinate. Runtime decoding derives it from the retained boundary and records
it in `deployment_contract.json`. A separately supplied conflicting value is
rejected. Expanding this fixed alias does not change the selected configuration.

The native representation also gives both comparison arms the same numeric
encoding for dataflow, optional-stage activity, and ordered LLM model choices.
Query-expansion components share one model selector when their declared model
lists agree. This avoids expressing the same model choice through different
inactive component branches. The model labels and algorithm choices remain
unchanged. Runtime resolution decodes labels on a copy; the configuration
associated with the GP observation retains the original optimizer coordinates.

Constrained numeric choices keep their physical units through Ax's transform
chain. For example, GPU choices `1, 2, 4` remain GPU counts when evaluating a
capacity inequality; they are not silently replaced with ordinal values
`0, 1, 2`. The shared Sobol transform rounds its continuous relaxation onto the
declared numeric grid, and Ax checks the resulting constraints before issuing
a trial. This representation is used consistently by both comparison arms.

## Placement and parallelism constraints

Stages in one resource group share a GPU pool. Its capacity is the largest
request in that group:

```text
group_capacity = max(stage_gpu_requests)
total_gpu_slots = sum(group_capacity for each separate group)
1 <= total_gpu_slots <= 4
```

For example, an encoder requesting two GPUs and a generator requesting four
can share one four-GPU group. If both request two GPUs, they can share a pair
or occupy separate pairs. The cut parameters select the grouping. Smaller
engines use the existing RAGO round-robin placement within a shared group;
different groups occupy disjoint slices of the selected device order.

The compiler translates the supported geometry into Ax parameter inequalities:

- Group capacities fit the declared GPU budget.
- Cut boundaries form RAGO's supported contiguous stage partitions.
- GPU and PP values agree with optional-stage activity.
- A unified LLM uses equal GPU counts, devices, and TP/PP for prefill and decode.
- Separate prefill/decode engines satisfy model and KV-transfer restrictions.
- `TP = num_gpus / PP` is integral and supported by the selected model.
- Decode capacity is at least request batch size.

GPU device orders are deduplicated using the complete pairwise topology
matrix over the declared inventory. Each retained value is an actual physical
order, such as `cuda:0,cuda:2,cuda:1,cuda:3`. The order has a fixed meaning
across pipelines. It is not an ordinal whose interpretation changes with a
pipeline-specific layout catalog.

These constraints concern structural legality. They do not estimate model
memory, rank deployments by predicted throughput, or guarantee that every
legal configuration fits GPU memory during execution.

## Native candidate generation

Both comparison arms follow the same sequence:

```text
configuration + declared constraints
                  |
          AxClient.get_next_trial()
                  |
       Ax initial design, then
       MixedSingleTaskGP + qLogNEHVI
                  |
        selected legal configuration
                  |
       exact runtime materialization
                  |
       measured objectives attached
       to the same optimizer coordinates
```

Both arms use the same registered `RAGStackSobol` compatibility wrapper around
Ax's Sobol generator. It retains Ax's Sobol draws, constraint rejection,
deduplication, seeded randomness, and native Hit-and-Run polytope fallback.
For restrictive constraints, the fallback starts from an interior point found
by Ax's native linear-programming initialization. It does not reuse the last
rounded discrete proposal as its starting point: that point can be a boundary
vertex from which the installed sampler repeatedly returns the same candidate.
The wrapper makes this correction consistently for both comparison arms.

`n_both_init: 10` remains a ten-point initial-design target. When the native
polytope fallback is needed, not every initialization point comes directly
from the Sobol sequence. Failures can also make the number of native evaluation
attempts exceed the initialization target. The separate 50-attempt cap remains
in force. The same seed does not imply identical initial configurations across
spaces with different parameters.

The native Ax/BoTorch generator performs acquisition optimization using the
configured `num_restarts`, `raw_samples`, and `max_tries` controls. In its
discrete local-search path, `max_tries` caps the batches attempted while finding
feasible starting points. Each batch contains `raw_samples` draws, and
initialization stops as soon as enough distinct feasible points exist for the
requested restarts. Both arms use `num_restarts: 20`, `raw_samples: 1024`, and
`max_tries: 65536`. This larger shared retry ceiling lets the native initializer
handle restrictive full-space constraints while keeping the same sampling and
local-search procedure. It does not add evaluation attempts. Finding starts
can take minutes of CPU time; the retry ceiling is not a runtime guarantee.

The runtime validates the selected coordinates and records the executed
placement, batching and derived retrieval boundary in `deployment_contract.json`.
Proposal checkpoints store Ax's pending trials and the search-space identity.
Start a new project when changing the search space.

## Supported scope

The initial native constraint compiler supports the paper's `static_gt`
pipeline on one four-GPU server, with minimum occupancy one GPU and per-stage
cap four. The supported optimizer is `ax_qnehvi_mixedgp`; other optimizer
families are rejected for `native_semantic_v1`. It supports the declared
sequential/ReAct dataflows, mandatory dense retrieval and vLLM generation,
compatible vLLM query expansion, supported
reranker data parallelism, and `llmlingua2` compression in the canonical stage
order. LLM model lists must be fixed or explicitly ordered; query-expansion
components must share the same model list.

The compiler verifies the model architecture assumptions used by its TP/PP
and KV-transfer inequalities. Unsupported models, stage orders, resource
bounds, or component combinations raise an error. They are not silently
removed from the requested domain or routed to a different optimizer.
