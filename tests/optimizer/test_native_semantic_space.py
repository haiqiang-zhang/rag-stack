"""Native-coordinate contracts; synthetic CPU inputs, no evaluator execution."""
from copy import deepcopy
from itertools import product

import pytest
import torch

from rag_stack.search_space.native_semantic_space import (
    ENCODING, compile_native_space, decode_pipeline_overrides,
)


@pytest.fixture(autouse=True)
def prohibit_cuda(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Native space tests must not probe or initialize CUDA")
    for method in ("is_available", "init", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, method, fail)


def config(*, full=True, optional=True):
    models = {"ordered": ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]}
    nodes = [
        {"stage": "semantic_retrieval", "modules": [{"component": "vectordb", "vectordb": "dense"}]},
        {"stage": "generator", "modules": [{"component": "vllm", "model": deepcopy(models)}]},
    ]
    if optional:
        nodes.insert(0, {"stage": "query_expansion", "optional": True, "modules": [
            {"component": "hyde", "model": deepcopy(models), "temperature": [0.0, 0.7]},
            {"component": "multi_query_expansion", "model": deepcopy(models), "temperature": [0.0, 0.7]},
        ]})
    design = {"available_gpus": [f"cuda:{index}" for index in range(4)]}
    if full:
        design.update(deployment_space="full", deployment_encoding="native",
                      batch_size_request=[1, 2, 4], batch_size_decode=[1, 2, 4])
    else:
        design.update(deployment_preset=["tp4_rr", "tp2_left"], batch_preset=["16x32", "128x128"])
    return {
        "global": {"eval_backend": "static_gt"},
        "algo_search_space": {"pipeline": {"rag_dataflow": ["sequential", {"react": {"max_iter": [3, 5]}}],
                                           "node_lines": [{"nodes": nodes}]}},
        "system": {"parameter_encoding": ENCODING, "system_space_owner": "optimizer",
                   "performance_source": "measured",
                   "cm_search_space": {"min_num_gpus": 1, "max_num_gpus": 4,
                                       "max_num_gpus_per_stage": 4, "gpus_per_server": 4},
                   "system_design_space": design},
    }


def compile_config(cfg):
    from rag_stack.search_space.rag_search_space import _extract_pipeline_mode_params, _make_param
    from rag_stack.search_space.system import extract_system_params
    parameters = _extract_pipeline_mode_params(cfg) + extract_system_params(cfg, _make_param)
    return compile_native_space(cfg, parameters)


def feasible(constraints, point):
    return all(sum(point[name] * weight for name, weight in constraint.constraint_dict.items())
               <= constraint.bound + 1e-8 for constraint in constraints)


def point(parameters, **updates):
    values = {parameter.name: parameter.values[0] for parameter in parameters}
    values.update(updates)
    return values


def test_paired_arms_have_identical_algorithm_coordinates_and_hierarchy():
    full, _, full_codec = compile_config(config())
    curated, _, curated_codec = compile_config(config(full=False))
    algorithm = lambda params: [(param.name, param.values, param.is_ordered,
                                  param.dependents if param.is_hierarchical else None)
                                 for param in params if not param.name.startswith("system__")]
    assert algorithm(full) == algorithm(curated)
    assert full_codec["scalar_label_maps"] == curated_codec["scalar_label_maps"]
    assert full_codec["shared_query_expansion_model"] == curated_codec["shared_query_expansion_model"]
    names = {parameter.name for parameter in full}
    assert "pipeline__sequential__query_expansion__model" in names
    assert "pipeline__sequential__query_expansion__hyde__model" not in names
    assert not any(name.startswith("system__active_") for name in names)
    assert "system__deployment_preset" not in names
    assert "system__gpu_layout" not in names


def test_numeric_pipeline_codec_preserves_optimizer_coordinates():
    _, _, codec = compile_config(config())
    raw = {"pipeline": {"sequential": {
        "rag_dataflow": 0, "generator": {"model": 1},
        "query_expansion": {"enabled": 1, "model": 2, "component": "hyde", "temperature": 0.7},
    }}}
    before = deepcopy(raw)
    runtime = decode_pipeline_overrides(raw, codec)
    assert raw == before
    selected = runtime["pipeline"]["sequential"]
    assert selected["rag_dataflow"] == "sequential"
    assert selected["generator"]["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert selected["query_expansion"]["enabled"] == "true"
    assert selected["query_expansion"]["model"] == "Qwen/Qwen2.5-7B-Instruct"
    raw["pipeline"]["sequential"]["query_expansion"].update(enabled=0, model=0)
    off = decode_pipeline_overrides(raw, codec)["pipeline"]["sequential"]["query_expansion"]
    assert off["enabled"] == "false" and "model" not in off


@pytest.mark.parametrize("react,enabled", [(0, 0), (0, 1), (1, 0)])
def test_rag_search_space_resolves_runtime_labels_without_relabeling_arm(react, enabled):
    from rag_stack.search_space.rag_search_space import RagSearchSpace

    cfg = config(full=False)
    adapter = RagSearchSpace.from_yaml(cfg)
    flat = point(adapter.ss.parameters.values(), pipeline__sequential__rag_dataflow=react,
                 pipeline__sequential__query_expansion__enabled=enabled,
                 pipeline__sequential__query_expansion__model=enabled * 2,
                 pipeline__sequential__generator__vllm__model=1)
    active = adapter.active_params(flat)
    flat = {name: value for name, value in flat.items() if name in active}
    adapter.ss.validate_membership(flat)
    decoded = adapter.decode_to_nested(flat)
    before = deepcopy(decoded)
    runtime, lines = adapter.resolve_pipeline_block(cfg, decoded)
    assert decoded == before
    assert runtime["rag_dataflow"] == ("react" if react else "sequential")
    nodes = {node["stage"]: node for line in lines for node in line["nodes"]}
    assert ("query_expansion" in nodes) == bool(enabled)
    assert nodes["generator"]["modules"][0]["model"] == "Qwen/Qwen2.5-7B-Instruct"
    if enabled:
        assert nodes["query_expansion"]["modules"][0]["model"] == "Qwen/Qwen2.5-7B-Instruct"


def test_react_and_optional_activity_constraints_are_explicit_before_generation():
    params, constraints, _ = compile_config(config(full=False))
    for react, enabled, model in product((0, 1), (0, 1), (0, 1, 2)):
        candidate = point(params, pipeline__sequential__rag_dataflow=react,
                          pipeline__sequential__query_expansion__enabled=enabled,
                          pipeline__sequential__query_expansion__model=model)
        assert feasible(constraints, candidate) == (enabled + react <= 1 and bool(model) == bool(enabled))
    dataflow = next(param for param in params if param.name == "pipeline__sequential__rag_dataflow")
    assert "pipeline__sequential__query_expansion__enabled" not in sum(dataflow.dependents.values(), [])


def test_gpu_features_remain_separate_and_zero_when_disabled():
    params, constraints, _ = compile_config(config())
    candidate = point(params)
    assert feasible(constraints, candidate)
    invalid = dict(candidate, system__num_gpus_query_expansion_prefill=1)
    assert not feasible(constraints, invalid)
    invalid = dict(candidate, system__pipeline_parallel_query_expansion_decode=1)
    assert not feasible(constraints, invalid)
    invalid = dict(candidate, system__cut_after_query_expansion_prefill=1)
    assert not feasible(constraints, invalid)
    for parameter in params:
        if parameter.name.startswith(("system__num_gpus_", "system__pipeline_parallel_", "system__batch_size_")):
            assert parameter.is_ordered and not parameter.log_scale


def test_retrieval_boundary_alias_has_one_gp_coordinate_and_exact_substitution():
    params, constraints, codec = compile_config(config())
    names = {parameter.name for parameter in params}
    alias = "system__cut_after_semantic_retrieval_encode"
    canonical = "system__cut_after_semantic_retrieval_vectorsearch"
    assert alias not in names and canonical in names
    assert codec["derived_deployment_coordinates"] == {
        "cut_after_semantic_retrieval_encode": "cut_after_semantic_retrieval_vectorsearch",
    }
    assert all(alias not in constraint.constraint_dict for constraint in constraints)


def test_model_kv_capability_is_conditional_on_ordered_model_identity():
    params, constraints, _ = compile_config(config(optional=False))
    candidate = point(params, system__num_gpus_generator_prefill=2,
                      system__cut_after_generator_prefill=1)
    # At cap four, saturated prefill fan-in 2 -> 1 is unsupported for the
    # first model but supported for the second. Width features remain equal.
    assert not feasible(constraints, candidate)
    candidate["pipeline__sequential__generator__vllm__model"] = 1
    assert feasible(constraints, candidate)
    candidate["system__pipeline_parallel_generator_prefill"] = 2
    assert not feasible(constraints, candidate)


def test_native_constraints_reject_over_budget_and_invalid_batch_without_repair():
    params, constraints, _ = compile_config(config(optional=False))
    base = point(params, pipeline__sequential__generator__vllm__model=1)
    assert feasible(constraints, base)
    disaggregated = dict(base, system__num_gpus_generator_prefill=4,
                         system__num_gpus_generator_decode=4,
                         system__cut_after_semantic_retrieval_vectorsearch=1)
    assert not feasible(constraints, disaggregated)
    assert not feasible(constraints, dict(base, system__batch_size_request=4, system__batch_size_decode=1))
    assert feasible(constraints, dict(base, system__batch_size_request=1, system__batch_size_decode=4))


@pytest.mark.parametrize("timeout", [0.002, 0.01, 0.05])
def test_timeout_is_an_independent_ax_coordinate_preserved_at_runtime(timeout):
    from ax.core.parameter import ChoiceParameter, ParameterType
    from rag_stack.search_space.native_deployment_layout import resolve_native_deployment
    from rag_stack.search_space.rag_search_space import RagSearchSpace

    cfg = config(optional=False)
    cfg["system"]["system_design_space"]["dynamic_batch_timeout_s"] = [0.002, 0.01, 0.05]
    adapter = RagSearchSpace.from_yaml(cfg)
    name = "system__dynamic_batch_timeout_s"
    parameter = adapter.ss.parameters[name]
    assert isinstance(parameter, ChoiceParameter)
    assert parameter.parameter_type is ParameterType.FLOAT
    assert parameter.values == [0.002, 0.01, 0.05]
    assert parameter.is_ordered
    assert not any(name in constraint.constraint_dict for constraint in adapter.ss.parameter_constraints)

    flat = point(adapter.ss.parameters.values(), **{name: timeout})
    active = adapter.active_params(flat)
    flat = {key: value for key, value in flat.items() if key in active}
    original = deepcopy(flat)
    adapter.ss.validate_membership(flat)
    decoded = adapter.decode_to_nested(flat)
    runtime, lines = adapter.resolve_pipeline_block(cfg, decoded)
    dims, _ = resolve_native_deployment(
        cfg, {"pipeline": runtime, "node_lines": lines}, decoded["system"],
    )
    assert flat == original
    assert decoded["system"]["dynamic_batch_timeout_s"] == timeout
    assert dims["dynamic_batch_timeout_s"] == timeout

    invalid = dict(flat, **{name: 0.005})
    with pytest.raises(ValueError, match="dynamic_batch_timeout_s"):
        adapter.ss.validate_membership(invalid)
    assert invalid[name] == 0.005


@pytest.mark.parametrize("mutation", ["different_qe_grids", "unsupported_model", "wrong_geometry"])
def test_unsupported_domains_fail_closed_instead_of_pruning(mutation):
    cfg = config()
    nodes = cfg["algo_search_space"]["pipeline"]["node_lines"][0]["nodes"]
    if mutation == "different_qe_grids":
        nodes[0]["modules"][0]["model"] = "Qwen/Qwen2.5-7B-Instruct"
    elif mutation == "unsupported_model":
        nodes[-1]["modules"][0]["model"] = "not-a-registered-model"
    else:
        cfg["system"]["cm_search_space"]["min_num_gpus"] = 4
    with pytest.raises(ValueError):
        compile_config(cfg)


@pytest.mark.parametrize("stage", ["passage_reranker", "passage_compressor"])
def test_unknown_auxiliary_parallelism_fails_before_ax_generation(stage):
    cfg = config()
    nodes = cfg["algo_search_space"]["pipeline"]["node_lines"][0]["nodes"]
    nodes.insert(-1, {"stage": stage, "optional": True, "modules": [{"component": "unknown_component"}]})
    with pytest.raises(ValueError, match="parallelism"):
        compile_config(cfg)


def test_curated_baseline_preserves_preset_labels_without_native_encoding():
    cfg = config(full=False)
    del cfg["system"]["parameter_encoding"]
    parameters, constraints, metadata = compile_config(cfg)
    choices = {param.name: param.values for param in parameters if param.name.startswith("system__")}
    assert choices == {
        "system__deployment_preset": ["tp4_rr", "tp2_left"],
        "system__batch_preset": ["16x32", "128x128"],
    }
    assert not constraints and not metadata
