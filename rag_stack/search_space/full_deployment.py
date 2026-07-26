"""Batch capacities and parallelism for the native full deployment space."""
from __future__ import annotations

import itertools

from rag_stack.performance_context import system_design_space


def _values(spec, name):
    if isinstance(spec, dict):
        if set(spec) != {"ordered"}:
            raise ValueError(f"{name} requires a finite list of positive integer capacities")
        spec = spec["ordered"]
    values = spec if isinstance(spec, list) else [spec]
    if not values or any(type(v) is not int or v < 1 for v in values):
        raise ValueError(f"{name} requires positive integer capacities")
    return sorted(set(values))


def batch_pairs(config):
    design = system_design_space(config["system"])
    requests = _values(design.get("batch_size_request", 16), "batch_size_request")
    if "batch_size_decode" not in design:
        return [(r, r) for r in requests]
    decodes = _values(design["batch_size_decode"], "batch_size_decode")
    pairs = [(r, d) for r in requests for d in decodes if d >= r]
    if not pairs:
        raise ValueError("No legal batch pair: batch_size_decode must be >= batch_size_request")
    return pairs


def _selected(preferences, design, key, default=None):
    if key in preferences:
        return preferences[key]
    value = design.get(key, default)
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError(f"Missing selected system parameter {key}")
        return value[0]
    if isinstance(value, dict):
        raise ValueError(f"Missing selected system parameter {key}")
    return value


def _powers(cap):
    return [1 << i for i in range(int(cap).bit_length())]


def _with_retrieval(stages):
    result = []
    for stage in stages:
        result.append(stage)
        if stage == "semantic_retrieval_encode":
            result.append("semantic_retrieval_vectorsearch")
    return result


def _parallel_plans(layout, resolved, request_batch, decode_batch):
    """Architecture-only TP/PP and KV-transfer constraints shared with GenZ."""
    from GenZ.parallelism import (
        NIXL_KV_TRANSFER_CAPABILITIES,
        check_disaggregated_parallelism, valid_parallelism_configs,
    )
    from rag_stack.taxonomy import TAXONOMY

    modules = {
        node["stage"]: node["modules"][0]
        for line in resolved.get("node_lines", [])
        for node in line.get("nodes", []) if node.get("modules")
    }
    per_engine = []
    for engine, entry in layout["engines"].items():
        stages = [s for s in entry["performance_stages"] if s in TAXONOMY.llm_performance_stages]
        if not stages:
            continue
        model = modules[engine].get("model")
        if not isinstance(model, str):
            raise ValueError(f"Full deployment requires a resolved model identity for {engine}")
        options = {}
        for stage in stages:
            record = layout["performance_stages"][stage]
            batch = decode_batch if record["role"] == "decode" else request_batch
            options[stage] = [
                (int(choice.tensor_parallel), int(choice.pipeline_parallel))
                for choice in valid_parallelism_configs(model, record["num_chips"], batch_size=batch)
            ]
        plans = []
        for values in itertools.product(*(options[stage] for stage in stages)):
            plan = dict(zip(stages, values))
            if entry["pd_serving"] == "collocated_pd":
                if len(set(values)) != 1:
                    continue
            elif len(stages) == 2:
                pre = next(s for s in stages if layout["performance_stages"][s]["role"] == "prefill")
                dec = next(s for s in stages if layout["performance_stages"][s]["role"] == "decode")
                verdict = check_disaggregated_parallelism(
                    model, prefill_tp=plan[pre][0], prefill_pp=plan[pre][1],
                    decode_tp=plan[dec][0], decode_pp=plan[dec][1],
                    capabilities=NIXL_KV_TRANSFER_CAPABILITIES,
                )
                if not verdict.feasible:
                    continue
            plans.append(plan)
        per_engine.append(plans)
    for plans in itertools.product(*per_engine):
        yield {stage: value for plan in plans for stage, value in plan.items()}
