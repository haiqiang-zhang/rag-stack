"""System-level search-space construction for RAG optimization.

Who owns the system/deployment design space is ``system.system_space_owner``
(:func:`rag_stack.performance_context.resolve_system_space_owner`):

* ``cost_model``: RAGO sweeps hardware deployment internally from
  ``system.cm_search_space``; no optimizer-facing deployment parameters are
  emitted (the decoupled search).
* ``optimizer``: the optimizer searches the ``system.system_design_space``
  block — runtime knobs plus native full-space coordinates or a
  ``deployment_preset`` category of named deployments. Exactly one deployment is then
  priced (CM fixed-placement) or launched (measured) per trial, per
  ``system.performance_source``.
"""

from __future__ import annotations

from typing import Callable, List

from ax.core.parameter import Parameter

from rag_stack.performance_context import (
    SYSTEM_SPACE_OWNER_OPTIMIZER,
    resolve_system_space_owner,
    system_design_space,
)
from rag_stack.search_space.ax_search_space_ops import SEP


MakeParam = Callable[[str, object], Parameter | None]


def extract_system_params(config: dict, make_param: MakeParam) -> List[Parameter]:
    """Dispatch system search-space construction by system-space owner."""
    if resolve_system_space_owner(config) == SYSTEM_SPACE_OWNER_OPTIMIZER:
        return extract_system_design_params(config, make_param)
    return extract_cost_model_system_params(config, make_param)


def extract_cost_model_system_params(
    config: dict, make_param: MakeParam,
) -> List[Parameter]:
    """Optimizer-facing system params when the COST MODEL owns the space.

    The cost model consumes ``system.cm_search_space`` directly and performs
    its own RAGO deployment sweep, so the optimizer only sees pipeline/corpus/
    vector DB parameters — plus the ``system.retrieval`` runtime knobs, which
    are optimizer-facing under BOTH owners (they parameterize the retrieval
    stage's execution, not the hardware deployment).
    """
    system = config.get("system") or {}
    return _extract_retrieval_params(system, make_param)


def optimizer_deployment_space(config: dict) -> str:
    """Return the deployment search method for an optimizer-owned paper baseline."""
    system = config.get("system") or {}
    design = system_design_space(system)
    mode = design.get("deployment_space")
    if mode is not None and mode != "full":
        raise ValueError("deployment_space must be 'full' when specified")

    parameter_encoding = system.get("parameter_encoding")
    if parameter_encoding not in (None, "native_semantic_v1"):
        raise ValueError("system.parameter_encoding must be native_semantic_v1 when specified")
    optimizer_type = (config.get("optimizer") or {}).get("type")
    if parameter_encoding and optimizer_type and optimizer_type != "ax_qnehvi_mixedgp":
        raise ValueError("native_semantic_v1 requires optimizer.type=ax_qnehvi_mixedgp")

    raw_keys = sorted(
        key for key in design
        if key in {"gpu_layout", "device_order"}
        or key.startswith(("num_gpus_", "pipeline_parallel_", "cut_after_", "active_"))
    )
    if raw_keys:
        raise ValueError(f"Remove raw layout dims {raw_keys} from system_design_space")
    if mode == "full":
        if design.get("deployment_encoding", "native") != "native":
            raise ValueError("deployment_space=full supports only deployment_encoding=native")
        if parameter_encoding != "native_semantic_v1":
            raise ValueError("deployment_space=full requires system.parameter_encoding=native_semantic_v1")
        if "deployment_preset" in design or "batch_preset" in design:
            raise ValueError("deployment_space=full cannot use deployment_preset or batch_preset")
        return "full"

    if "deployment_encoding" in design:
        raise ValueError("deployment_encoding is only valid with deployment_space=full")
    if not design.get("deployment_preset"):
        raise ValueError("Optimizer-owned deployments require deployment_preset or deployment_space=full")
    return "preset"


def extract_system_design_params(
    config: dict, make_param: MakeParam,
) -> List[Parameter]:
    """Extract runtime knobs and preset names; native geometry is compiled by Ax."""
    optimizer_deployment_space(config)
    system = config.get("system") or {}
    params = _extract_retrieval_params(system, make_param)
    for key, value in system_design_space(system).items():
        if key in _DERIVED_KNOBS or key in {"available_gpus", "deployment_space", "deployment_encoding"}:
            continue
        param = make_param(f"system{SEP}{key}", value)
        if param is not None:
            params.append(param)
    return params


def _extract_retrieval_params(
    system: dict, make_param: MakeParam,
) -> List[Parameter]:
    """Optimizer-facing dims from the ``system.retrieval`` block (both owners).

    Only ``faiss_num_threads`` (OMP threads for the FAISS search) is
    optimizer-facing here. ``faiss_ivf_parallel_mode`` is SYSTEM design space and
    is deliberately NOT an optimizer dim: the cost model manages it as a
    default-ON deployment axis inside its own sweep (per-batch argmin over
    {0,1} in ``sweep_inputs._retrieval_parallel_modes``; pin with a scalar
    ``system.retrieval.faiss_ivf_parallel_mode``). Neither knob ever enters the
    index-build signature (search-time only — the same on-disk index serves
    every value).
    """
    retrieval = system.get("retrieval") or {}
    params: List[Parameter] = []
    if isinstance(retrieval, dict):
        allowed = {"faiss_num_threads"}
        for key, value in retrieval.items():
            if key not in allowed:
                continue
            param = make_param(f"system{SEP}{key}", value)
            if param is not None:
                params.append(param)
    return params


_DERIVED_KNOBS = frozenset({
    "vllm_gpu_memory_utilization",
    "vllm_max_num_batched_tokens",
    "tensor_parallel_vllm",
    "pipeline_parallel_vllm",
    "serving_mode",
})
