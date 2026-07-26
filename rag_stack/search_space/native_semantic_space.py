"""Semantic deployment coordinates for Ax's native constrained generator.

The paired curated/full experiment uses this same pipeline codec. Full-space
GPU requests, placement boundaries and parallelism remain separate numeric
features; legal deployment inequalities are passed to Ax before generation.
There is no configuration catalogue, candidate pool, projection or objective
evaluation in this compiler.

This initial compiler deliberately supports the paper's single-server,
four-GPU, static evaluator domain. Unsupported model/geometry combinations
raise instead of silently narrowing the algorithm grid.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache

from ax.core.parameter import ChoiceParameter, ParameterType

from rag_stack.performance_context import (
    SYSTEM_SPACE_OWNER_OPTIMIZER, resolve_system_space_owner, system_design_space,
)
from rag_stack.search_space.ax_linear_constraint import NativeLinearConstraint
from rag_stack.search_space.system import optimizer_deployment_space

ENCODING = "native_semantic_v1"
PREFIX = "pipeline__sequential__"
SUPPORTED_STAGES = (
    "query_expansion", "semantic_retrieval", "passage_reranker",
    "passage_compressor", "prompt_maker", "generator",
)


def uses_native_semantic_space(config):
    return (resolve_system_space_owner(config) == SYSTEM_SPACE_OWNER_OPTIMIZER
            and (config.get("system") or {}).get("parameter_encoding") == ENCODING)


def _numeric(name, values, *, dependents=None):
    return ChoiceParameter(
        name=name, parameter_type=ParameterType.INT, values=sorted(set(values)),
        is_ordered=True, sort_values=True, log_scale=False, dependents=dependents,
    )


def _replace_dependents(parameter, dependents):
    result = parameter.clone()
    # Ax has no public setter for a cloned choice's hierarchy. Reconstruct
    # the choice, preserving its original numerical/categorical treatment.
    if isinstance(parameter, ChoiceParameter):
        result = ChoiceParameter(
            name=parameter.name, parameter_type=parameter.parameter_type,
            values=list(parameter.values), is_ordered=parameter.is_ordered,
            sort_values=parameter.sort_values, log_scale=parameter.log_scale, dependents=dependents or None,
            is_fidelity=parameter.is_fidelity, target_value=parameter.target_value,
        )
    return result


def _model_labels(module):
    value = module.get("model")
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], str):
        return list(value)
    if isinstance(value, dict) and set(value) == {"ordered"}:
        labels = value["ordered"]
        if (isinstance(labels, list) and labels
                and all(isinstance(label, str) for label in labels)
                and len(set(labels)) == len(labels)):
            return list(labels)
    raise ValueError("native_semantic_v1 requires fixed or explicitly ordered LLM model identities")


def _pipeline(config):
    if (config.get("global") or {}).get("eval_backend", "static_gt") != "static_gt":
        raise ValueError("native_semantic_v1 currently supports the static_gt backend")
    block = (config.get("algo_search_space") or {}).get("pipeline") or {}
    if "methods" in block or "node_lines" not in block:
        raise ValueError("native_semantic_v1 requires one static node_lines pipeline")
    nodes = [node for line in block["node_lines"] for node in line.get("nodes", [])]
    names = [node.get("stage") for node in nodes]
    if (len(set(names)) != len(names) or any(name not in SUPPORTED_STAGES for name in names)
            or names != sorted(names, key=SUPPORTED_STAGES.index)):
        raise ValueError("native_semantic_v1 requires the declared static stage order without duplicates")
    by_stage = {node["stage"]: node for node in nodes}
    for stage in ("semantic_retrieval", "generator"):
        if stage not in by_stage or by_stage[stage].get("optional", False):
            raise ValueError(f"native_semantic_v1 requires mandatory {stage}")
    modules = by_stage["semantic_retrieval"].get("modules") or []
    if len(modules) != 1 or modules[0].get("component") != "vectordb":
        raise ValueError("native_semantic_v1 currently requires one dense vectordb retrieval stage")
    generator = by_stage["generator"].get("modules") or []
    if len(generator) != 1 or generator[0].get("component") != "vllm":
        raise ValueError("native_semantic_v1 currently requires the vllm generator")
    from rag_stack.search_space.rag_search_space import parse_dataflow_spec
    flows, _ = parse_dataflow_spec(block.get("rag_dataflow", ["sequential"]))
    if set(flows).difference({"sequential", "react"}):
        raise ValueError("native_semantic_v1 supports sequential/react dataflow only")
    if "react" in flows:
        for stage in ("query_expansion", "passage_compressor"):
            if stage in by_stage and not by_stage[stage].get("optional", False):
                raise ValueError(f"{stage} must be optional when react is in the native search domain")
    return by_stage, flows


@lru_cache(maxsize=64)
def _small_kv_prefix(labels, cap):
    """Verify the precise architecture assumptions behind the inequalities.

    With at most four GPUs and power-of-two requests, the only potentially
    architecture-dependent disaggregated pair is (prefill=2, decode=1).
    Verify that fact using GenZ, including every unified TP/PP allocation.
    """
    from GenZ.parallelism import check_disaggregated_parallelism, check_model_parallelism
    powers = [value for value in (1, 2, 4) if value <= cap]
    restricted = []
    for label in labels:
        for width in powers:
            for pp in powers:
                if pp <= width and not check_model_parallelism(label, width // pp, pp).feasible:
                    raise ValueError(f"Model {label!r} needs a richer native TP/PP constraint encoding")
        small = not check_disaggregated_parallelism(label, prefill_tp=2, decode_tp=1).feasible
        for pre in powers:
            for dec in powers:
                if pre + dec > cap:
                    continue
                feasible = check_disaggregated_parallelism(label, prefill_tp=pre, decode_tp=dec).feasible
                if feasible != (not small or (pre, dec) != (2, 1)):
                    raise ValueError(f"Model {label!r} needs a richer native KV-transfer constraint encoding")
        restricted.append(small)
    count = sum(restricted)
    if restricted != [True] * count + [False] * (len(labels) - count):
        raise ValueError("Restricted KV-transfer models must form a prefix of the declared model ordering")
    return count


def compile_native_space(config, parameters):
    """Return parameters, Ax inequalities and the common pipeline codec.

    Activation is explicit through ``system.parameter_encoding``. Both arms
    must opt in: numeric dataflow/enabled/model coordinates and the shared QE
    model selector otherwise introduce a representation difference themselves.
    """
    if not uses_native_semantic_space(config):
        return parameters, [], {}
    nodes, flows = _pipeline(config)
    original = {parameter.name: parameter.clone() for parameter in parameters}
    converted = {}
    constraints = []
    metadata = {"encoding": ENCODING, "scalar_label_maps": {}, "label_paths": {}}

    def add(coefficients, bound):
        coefficients = {name: float(value) for name, value in coefficients.items() if value}
        constraints.append(NativeLinearConstraint.from_coefficients(coefficients, bound))

    def numeric_labels(name, labels, path, *, key_mapping=None):
        source = original[name]
        mapping = key_mapping or {label: index for index, label in enumerate(labels)}
        dependents = None
        if source.is_hierarchical:
            dependents = {mapping[label]: list(children) for label, children in source.dependents.items()}
        converted[name] = _numeric(name, mapping.values(), dependents=dependents)
        metadata["scalar_label_maps"][name] = list(labels)
        metadata["label_paths"][name] = list(path)

    dataflow_name = PREFIX + "rag_dataflow"
    if dataflow_name in original:
        numeric_labels(dataflow_name, ["sequential", "react"],
                       ["pipeline", "sequential", "rag_dataflow"])
    optional = {}
    for stage, node in nodes.items():
        if node.get("optional", False):
            name = PREFIX + stage + "__enabled"
            if name not in original:
                raise ValueError(f"Missing native activity parameter {name}")
            numeric_labels(name, ["false", "true"], ["pipeline", "sequential", stage, "enabled"])
            optional[stage] = name
            if stage in {"query_expansion", "passage_compressor"}:
                if dataflow_name in original:
                    add({name: 1, dataflow_name: 1}, 1)
                elif flows == ["react"]:
                    add({name: 1}, 0)

    generator_labels = _model_labels(nodes["generator"]["modules"][0])
    generator_name = PREFIX + "generator__vllm__model"
    if generator_name in original:
        numeric_labels(generator_name, generator_labels, ["pipeline", "sequential", "generator", "model"])

    removed = set()
    shared_name = PREFIX + "query_expansion__model"
    qe_labels = []
    if "query_expansion" in nodes:
        modules = nodes["query_expansion"].get("modules") or []
        if not modules or any(module.get("generator_backend", "vllm") != "vllm" for module in modules):
            raise ValueError("native_semantic_v1 requires vllm query-expansion modules")
        grids = [_model_labels(module) for module in modules]
        if any(grid != grids[0] for grid in grids[1:]):
            raise ValueError("QE components must have identical ordered model grids for the shared native selector")
        qe_labels = grids[0]
        removed.update(PREFIX + "query_expansion__" + module["component"] + "__model" for module in modules)
        off = "query_expansion" in optional
        values = list(range(len(qe_labels) + int(off)))
        if len(values) > 1:
            converted[shared_name] = _numeric(shared_name, values)
            metadata["shared_query_expansion_model"] = {
                "name": shared_name, "labels": qe_labels, "off_code": 0 if off else None,
                "components": [module["component"] for module in modules],
            }
            if off:
                enabled = optional["query_expansion"]
                add({enabled: 1, shared_name: -1}, 0)
                add({shared_name: 1, enabled: -len(qe_labels)}, 0)

    # Constraints must reference always-present parameters. Detach only the
    # numeric activity roots; their component/temperature children retain the
    # original native hierarchy. The shared model selector is also a root.
    detached = {optional[stage] for stage in ("query_expansion", "passage_compressor") if stage in optional}
    result = []
    for name, parameter in original.items():
        if name in removed:
            continue
        parameter = converted.pop(name, parameter)
        if isinstance(parameter, ChoiceParameter) and parameter.is_hierarchical:
            deps = {value: [child for child in children
                            if child not in removed and child not in detached]
                    for value, children in parameter.dependents.items()}
            parameter = _replace_dependents(parameter, deps)
        result.append(parameter)
    result.extend(converted.values())

    system = config.get("system") or {}
    design = system_design_space(system)
    if optimizer_deployment_space(config) == "preset":
        metadata["deployment_domain"] = "curated"
        return result, constraints, metadata

    search = system.get("cm_search_space") or {}
    devices = design.get("available_gpus") or []
    maximum = int(search.get("max_num_gpus", len(devices)))
    cap = int(search.get("max_num_gpus_per_stage", maximum))
    if (maximum != 4 or cap != 4 or len(devices) != 4
            or int(search.get("min_num_gpus", 1)) != 1
            or int(search.get("gpus_per_server", 4)) != 4):
        raise ValueError("native_semantic_v1 requires one four-GPU server, cap=4 and min_num_gpus=1")
    from rag_stack.runtime_parallelism import RERANKER_MEASURED_DP_COMPONENTS
    if "passage_reranker" in nodes and any(
        module.get("component") not in RERANKER_MEASURED_DP_COMPONENTS
        for module in nodes["passage_reranker"].get("modules", [])
    ):
        raise ValueError("Native full-space rerankers must all support measured data parallelism")
    if "passage_compressor" in nodes and any(
        module.get("component") != "llmlingua2"
        for module in nodes["passage_compressor"].get("modules", [])
    ):
        raise ValueError("Native full-space compression currently supports llmlingua2 data parallelism")
    from rag_stack.search_space.deployment_constraints import (
        compile_budget_constraints, compile_parallel_constraints, compile_structural_constraints,
    )
    from rag_stack.search_space.native_deployment_layout import native_device_orders
    from rag_stack.cost_model.candidate_layout import stage_placement_groups

    stage_order = []
    for stage in nodes:
        if stage in {"query_expansion", "generator"}:
            stage_order.extend((stage + "_prefill", stage + "_decode"))
        elif stage == "semantic_retrieval":
            stage_order.extend(("semantic_retrieval_encode", "semantic_retrieval_vectorsearch"))
        elif stage != "prompt_maker":
            stage_order.append(stage)
    gpu_stages = [stage for stage in stage_order if stage != "semantic_retrieval_vectorsearch"]
    width_names = [None if stage == "semantic_retrieval_vectorsearch" else "system__num_gpus_" + stage
                   for stage in stage_order]
    cut_names = ["system__cut_after_" + stage for stage in stage_order[:-1]]
    active_controls = {}
    for stage in gpu_stages:
        logical = stage.removesuffix("_prefill").removesuffix("_decode")
        enabled = optional.get(logical)
        values = [0, 1, 2, 4] if enabled else [1, 2, 4]
        width = "system__num_gpus_" + stage
        result.append(_numeric(width, values))
        if enabled:
            active_controls[stage] = enabled
            add({enabled: 1, width: -1}, 0)
            add({width: 1, enabled: -cap}, 0)
        if stage.endswith(("_prefill", "_decode")):
            pp = "system__pipeline_parallel_" + stage
            result.append(_numeric(pp, values))
            if enabled:
                add({enabled: 1, pp: -1}, 0)
                add({pp: 1, enabled: -cap}, 0)
    result.extend(_numeric(name, [0, 1]) for name in cut_names)
    orders = native_device_orders(config)
    if len(orders) > 1:
        result.append(ChoiceParameter(name="system__device_order", parameter_type=ParameterType.STRING,
                                      values=orders, is_ordered=False, sort_values=False))
    else:
        metadata["fixed_device_order"] = orders[0]

    geometry_constraints = list(compile_budget_constraints(width_names, cut_names, maximum, max_stage_gpus=cap))
    geometry_constraints.extend(compile_structural_constraints(
        stage_order, cut_names, active_controls, placement_strategies=stage_placement_groups,
        placement_policies=search.get("placement_policy", ["collocated", "disaggregated"]),
        min_num_gpus=1, max_num_gpus=maximum, max_num_gpus_per_stage=cap,
        allow_decode_collocation=bool(search.get("allow_decode_collocation", True)),
    ))
    for engine, labels, model_name in (("generator", generator_labels, generator_name),
                                        ("query_expansion", qe_labels, shared_name)):
        if not labels:
            continue
        pre, dec = "system__num_gpus_" + engine + "_prefill", "system__num_gpus_" + engine + "_decode"
        enabled = optional.get(engine)
        geometry_constraints.extend(compile_parallel_constraints(
            pre, dec, "system__pipeline_parallel_" + engine + "_prefill",
            "system__pipeline_parallel_" + engine + "_decode", "system__cut_after_" + engine + "_prefill",
            max_gpus=cap, enabled_name=enabled,
        ))
        small_count = _small_kv_prefix(tuple(labels), cap)
        if small_count:
            if small_count == len(labels):
                add({pre: 1, dec: -1}, 0)
            else:
                coefficients = {pre: small_count, dec: -small_count, model_name: -1}
                if enabled:
                    coefficients[enabled] = 1
                add(coefficients, 0)
    for constraint in geometry_constraints:
        add(constraint.coefficients, constraint.bound)

    by_name = {parameter.name: parameter for parameter in result}
    request, decode = "system__batch_size_request", "system__batch_size_decode"
    # Installed Ax detects powers-of-two choices as logarithmic by default;
    # linear inequalities here are expressed in the original batch units.
    for name in (request, decode):
        if name in by_name:
            parameter = by_name[name]
            if not isinstance(parameter, ChoiceParameter) or any(type(value) is not int or value <= 0 for value in parameter.values):
                raise ValueError("Native constrained batching requires finite positive integer choices")
            replacement = _numeric(name, parameter.values)
            result[result.index(parameter)] = replacement
            by_name[name] = replacement
    coefficients, bound = {}, 0
    for name, key, sign in ((request, "batch_size_request", 1), (decode, "batch_size_decode", -1)):
        if name in by_name:
            coefficients[name] = sign
        else:
            value = design.get(key, design.get("batch_size_request", 16))
            if isinstance(value, list) and len(value) == 1:
                value = value[0]
            if type(value) is not int or value <= 0:
                raise ValueError(f"Missing finite native batch parameter {name}")
            bound -= sign * value
    if coefficients:
        add(coefficients, bound)
    elif bound < 0:
        raise ValueError("batch_size_decode must be >= batch_size_request")

    # RAGO keeps dense encoding and its CPU vector search in the same
    # partition context: their two boundary indicators are always equal.
    # A duplicate feature creates a zero-volume equality in Ax's continuous
    # relaxation. Retain one semantic boundary and substitute it exactly in
    # every inequality, without changing any executable deployment choice.
    aliases = {"system__cut_after_semantic_retrieval_encode":
               "system__cut_after_semantic_retrieval_vectorsearch"}
    result = [parameter for parameter in result if parameter.name not in aliases]
    substituted = {}
    for constraint in constraints:
        coefficients = {}
        for name, weight in constraint.constraint_dict.items():
            canonical = aliases.get(name, name)
            coefficients[canonical] = coefficients.get(canonical, 0.0) + weight
        coefficients = {name: weight for name, weight in coefficients.items() if weight}
        if not coefficients:
            if constraint.bound < 0:
                raise ValueError("Native deployment boundary alias contradicts a structural constraint")
            continue
        key = (tuple(sorted(coefficients.items())), constraint.bound)
        substituted.setdefault(key, NativeLinearConstraint.from_coefficients(coefficients, constraint.bound))
    constraints = list(substituted.values())
    metadata["derived_deployment_coordinates"] = {
        name.removeprefix("system__"): canonical.removeprefix("system__")
        for name, canonical in aliases.items()
    }
    metadata.update(deployment_domain="full", stage_order=stage_order,
                    constraint_count=len(constraints), max_num_gpus=maximum)
    return result, constraints, metadata


def decode_pipeline_overrides(decoded_config, codec_metadata):
    """Translate numeric pipeline labels on a copy for runtime resolution.

    Optimizer configs and Ax observation arms retain their numeric semantic
    coordinates, so observation attachment cannot accidentally relabel a point.
    """
    result = deepcopy(decoded_config)
    if not codec_metadata:
        return result
    for name, labels in codec_metadata.get("scalar_label_maps", {}).items():
        path = codec_metadata["label_paths"][name]
        parent = result
        for key in path[:-1]:
            if not isinstance(parent, dict) or key not in parent:
                parent = None
                break
            parent = parent[key]
        if parent is None or path[-1] not in parent:
            continue
        code = parent[path[-1]]
        if type(code) is not int or not 0 <= code < len(labels):
            raise ValueError(f"Invalid native code {code!r} for {name}")
        parent[path[-1]] = labels[code]
    shared = codec_metadata.get("shared_query_expansion_model")
    if shared:
        overrides = result.get("pipeline", {}).get("sequential", {}).get("query_expansion", {})
        if "model" in overrides:
            code = overrides["model"]
            offset = int(shared["off_code"] is not None)
            if type(code) is not int or not 0 <= code < len(shared["labels"]) + offset:
                raise ValueError(f"Invalid native QE model code {code!r}")
            if shared["off_code"] is not None and code == shared["off_code"]:
                overrides.pop("model")
            else:
                overrides["model"] = shared["labels"][code - offset]
    return result
