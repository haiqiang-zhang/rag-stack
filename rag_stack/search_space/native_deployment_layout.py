"""Compile semantic native-Ax deployment coordinates without changing them.

GPU counts, PP widths, partition boundaries and physical rank order describe
the actual deployment. Disabled axes use zero. RAGO still owns within-group
placement; this module supplies one exact requested mapping, never a nearest
layout, proposal pool, or performance-based choice.
"""
from __future__ import annotations

import copy
import itertools

from rag_stack.performance_context import system_design_space
from rag_stack.search_space.full_deployment import (
    _parallel_plans, _powers, _selected, _with_retrieval, batch_pairs,
)
from rag_stack.search_space.system import optimizer_deployment_space

CONTRACT = "native_full_deployment_semantic_v1"
STRUCTURAL_PREFIXES = ("num_gpus_", "pipeline_parallel_", "cut_after_", "active_")
CUT_ALIASES = {
    "cut_after_semantic_retrieval_encode": "cut_after_semantic_retrieval_vectorsearch",
}


def structural_key(key):
    return key == "device_order" or key.startswith(STRUCTURAL_PREFIXES)


def native_device_orders(config):
    """Global physical rank-order representatives, independent of stage choices.

    Compare the complete pairwise link matrix over the full GPU inventory.
    This preserves every topology distinction in every possible prefix/group
    partition while removing global renamings of equivalent GPUs. Values are
    actual ordered device names, not ranks into a pipeline-dependent catalog.
    """
    from rago.config import _layout_signature
    from rag_stack.cost_model.interconnect_topology import rago_device_topology

    system = config["system"]
    devices, links = rago_device_topology(system)
    if not 1 <= len(devices) <= 4 or len(set(devices)) != len(devices):
        raise ValueError("Native full deployment requires one to four distinct declared GPUs")
    seen, result = set(), []
    for order in itertools.permutations(devices):
        signature = _layout_signature([list(order)], links)
        if signature not in seen:
            seen.add(signature)
            result.append(",".join(order))
    return result


def _structural_axes(config):
    from rag_stack.search_space.placement import possible_measured_gpu_stage_lists
    from rag_stack.taxonomy import TAXONOMY

    gpu, parallel, cuts = set(), set(), set()
    for shape in possible_measured_gpu_stage_lists(config):
        gpu.update(shape)
        parallel.update(stage for stage in shape if stage in TAXONOMY.llm_performance_stages)
        cuts.update(_with_retrieval(shape)[:-1])
    return gpu, parallel, cuts


def _coordinate(preferences, name, choices, *, inactive=False):
    if name not in preferences:
        # Fixed coordinates may be omitted by Ax; a disabled coordinate is
        # still represented explicitly when its declared domain is not fixed.
        if len(choices) == 1 and not inactive:
            return next(iter(choices))
        raise ValueError(f"Missing native deployment coordinate {name}")
    value = preferences[name]
    if type(value) is not int or value not in choices:
        suffix = "; inactive axes must be exactly zero" if inactive else ""
        raise ValueError(f"Invalid native deployment coordinate {name}={value!r}{suffix}")
    return value


def resolve_native_deployment(config, resolved, preferences):
    """Validate then materialize the exact semantic coordinates supplied by Ax."""
    from rag_stack.cost_model.candidate_layout import materialize_stage_layout, update_candidate_parallelism
    from rag_stack.search_space.placement import (
        measured_gpu_stages, passage_reranker_components, reranker_has_measured_data_parallelism,
    )

    system = config["system"]
    design = system_design_space(system)
    if optimizer_deployment_space(config) != "full":
        raise ValueError("Native deployment resolution requires deployment_space=full")
    devices = list(design["available_gpus"])
    search = system.get("cm_search_space") or {}
    minimum = int(search.get("min_num_gpus", 1))
    maximum = int(search.get("max_num_gpus", len(devices)))
    cap = int(search.get("max_num_gpus_per_stage", maximum))
    if not (1 <= minimum <= maximum <= len(devices) <= 4 and 1 <= cap <= 4):
        raise ValueError("Native deployment requires valid GPU bounds within a four-GPU inventory")
    request = _selected(preferences, design, "batch_size_request", 16)
    decode = _selected(preferences, design, "batch_size_decode", request)
    if type(request) is not int or type(decode) is not int or (request, decode) not in batch_pairs(config):
        raise ValueError("Illegal batch pair; native deployment never clamps decode capacity")

    gpu_axes, parallel_axes, cut_axes = _structural_axes(config)
    active_gpu = measured_gpu_stages(resolved)
    stages = _with_retrieval(active_gpu)
    if not stages:
        raise ValueError("Native deployment requires at least one active GPU stage")
    active_cuts = set(stages[:-1])
    if not set(active_gpu).issubset(gpu_axes):
        raise ValueError("Resolved pipeline contains GPU stages outside the declared search space")
    known = ({"num_gpus_" + stage for stage in gpu_axes}
             | {"pipeline_parallel_" + stage for stage in parallel_axes}
             | {"cut_after_" + stage for stage in cut_axes} | {"device_order"})
    unknown = {key for key in preferences if structural_key(key)} - known
    if unknown:
        raise ValueError(f"Unknown native deployment coordinates: {sorted(unknown)}")

    # RAGO permits CPU retrieval either inside a GPU interval or alone. Its
    # before/after cuts therefore coincide. One optimizer coordinate controls
    # both physical boundaries; expanding this fixed alias is decoding, not a
    # change to an optimizer-selected placement.
    structural_preferences = dict(preferences)
    derived = {}
    for alias, source in CUT_ALIASES.items():
        if alias not in known or source not in known:
            continue
        if source not in preferences:
            raise ValueError(f"Missing native deployment coordinate {source}")
        if alias in preferences and preferences[alias] != preferences[source]:
            raise ValueError(f"Redundant retrieval cut {alias} must equal {source}; no repair was performed")
        if alias not in preferences:
            structural_preferences[alias] = preferences[source]
        derived[alias] = preferences[source]

    coordinates = {}
    powers = set(_powers(min(cap, maximum)))
    for stage in sorted(gpu_axes):
        inactive = stage not in active_gpu
        key = f"num_gpus_{stage}"
        coordinates[key] = _coordinate(structural_preferences, key, {0} if inactive else powers, inactive=inactive)
    for stage in sorted(parallel_axes):
        inactive = stage not in active_gpu
        key = f"pipeline_parallel_{stage}"
        coordinates[key] = _coordinate(structural_preferences, key, {0} if inactive else powers, inactive=inactive)
    for stage in sorted(cut_axes):
        inactive = stage not in active_cuts
        key = f"cut_after_{stage}"
        coordinates[key] = _coordinate(structural_preferences, key, {0} if inactive else {0, 1}, inactive=inactive)

    orders = native_device_orders(config)
    order = preferences.get("device_order", orders[0] if len(orders) == 1 else None)
    if order not in orders:
        raise ValueError("device_order must name a declared global topology representative; no order remapping was performed")
    if set(order.split(",")) != set(devices):
        raise ValueError("The topology inventory must match the declared system design-space inventory")
    coordinates["device_order"] = order

    groups = [[]]
    for index, stage in enumerate(stages):
        groups[-1].append(stage)
        if index < len(stages) - 1 and coordinates[f"cut_after_{stage}"]:
            groups.append([])
    widths = {stage: coordinates[f"num_gpus_{stage}"] for stage in active_gpu}
    if ("passage_reranker" in widths and widths["passage_reranker"] != 1
            and not reranker_has_measured_data_parallelism(passage_reranker_components(resolved))):
        raise ValueError("The selected reranker component does not support measured data parallelism")
    layout = materialize_stage_layout(groups, widths, devices, order.split(","), search)
    desired = {}
    for stage in parallel_axes.intersection(active_gpu):
        width = coordinates[f"num_gpus_{stage}"]
        pp = coordinates[f"pipeline_parallel_{stage}"]
        if width % pp:
            raise ValueError(f"Pipeline parallelism must divide the GPU request for {stage}")
        desired[stage] = (width // pp, pp)
    if desired not in _parallel_plans(layout, resolved, request, decode):
        raise ValueError("Requested TP/PP violates model architecture, unified-engine, or KV-transfer constraints")
    for stage, (tp, pp) in desired.items():
        update_candidate_parallelism(layout, stage, tp=tp, pp=pp)
    layout["source"] = "native_full_deployment"

    dims = {"available_gpus": devices, "candidate_system_layout": layout}
    for key in design:
        if key not in {"deployment_space", "deployment_encoding", "available_gpus"} and not structural_key(key):
            dims[key] = _selected(preferences, design, key)
    dims.update(batch_size_request=request, batch_size_decode=decode)
    return dims, {"contract": CONTRACT, "coordinates": copy.deepcopy(coordinates),
                  "derived_coordinates": copy.deepcopy(derived),
                  "batch_size_request": request, "batch_size_decode": decode}
