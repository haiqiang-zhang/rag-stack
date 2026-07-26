"""CPU metadata checks for exact semantic deployment materialization."""
from copy import deepcopy
import itertools

import pytest

from rag_stack.search_space.native_deployment_layout import (
    CONTRACT, CUT_ALIASES, _structural_axes, native_device_orders, resolve_native_deployment,
)


@pytest.fixture(autouse=True)
def forbid_cuda_and_network_metadata(monkeypatch):
    import torch

    def forbidden(*args, **kwargs):
        pytest.fail("Native layout checks must not probe or initialize CUDA")

    for name in ("is_available", "device_count", "current_device", "init", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    if hasattr(torch._C, "_cuda_init"):
        monkeypatch.setattr(torch._C, "_cuda_init", forbidden)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def config(*, topology=True):
    nodes = [
        {"stage": "query_expansion", "optional": True, "modules": [
            {"component": "multi_query_expansion", "model": "Qwen/Qwen2.5-1.5B-Instruct"}]},
        {"stage": "semantic_retrieval", "modules": [{"component": "vectordb", "vectordb": "dense"}]},
        {"stage": "generator", "modules": [{"component": "vllm", "model": "Qwen/Qwen2.5-7B-Instruct"}]},
    ]
    result = {
        "algo_search_space": {"pipeline": {"node_lines": [{"nodes": nodes}]}},
        "system": {
            "system_space_owner": "optimizer", "parameter_encoding": "native_semantic_v1",
            "cm_search_space": {"placement_policy": ["collocated", "disaggregated"],
                "min_num_gpus": 1, "max_num_gpus": 4, "max_num_gpus_per_stage": 4,
                "gpus_per_server": 4},
            "system_design_space": {
                "deployment_space": "full", "deployment_encoding": "native",
                "available_gpus": [f"cuda:{index}" for index in range(4)],
                "batch_size_request": [1, 2, 4], "batch_size_decode": [1, 2, 4],
                "dynamic_batch_timeout_s": 0.002,
            },
        },
    }
    if topology:
        result["system"]["interconnect"] = {"gpu_gpu": {
            "bandwidth_gbps": 300, "latency_us": 0.4,
            "fallback": {"bandwidth_gbps": 54, "latency_us": 1.0},
            "links": [{"devices": [f"cuda:{offset}", f"cuda:{offset+1}"],
                       "bandwidth_gbps": 300, "latency_us": 0.4} for offset in (0, 2)],
        }}
    return result


def resolved(config, *, expansion=False):
    value = deepcopy(config["algo_search_space"]["pipeline"])
    if not expansion:
        value["node_lines"][0]["nodes"] = [
            node for node in value["node_lines"][0]["nodes"] if node["stage"] != "query_expansion"
        ]
    return value


def point(config, *, expansion=False):
    gpu, parallel, cuts = _structural_axes(config)
    values = {**{f"num_gpus_{stage}": 0 for stage in gpu},
              **{f"pipeline_parallel_{stage}": 0 for stage in parallel},
              **{f"cut_after_{stage}": 0 for stage in cuts},
              "device_order": native_device_orders(config)[0],
              "batch_size_request": 1, "batch_size_decode": 1}
    values.update(num_gpus_semantic_retrieval_encode=2, num_gpus_generator_prefill=4,
                  num_gpus_generator_decode=4, pipeline_parallel_generator_prefill=1,
                  pipeline_parallel_generator_decode=1)
    if expansion:
        values.update(num_gpus_query_expansion_prefill=1, num_gpus_query_expansion_decode=1,
                      pipeline_parallel_query_expansion_prefill=1,
                      pipeline_parallel_query_expansion_decode=1)
    return values


def test_global_device_order_representatives_preserve_all_pairwise_topologies():
    from rago.config import _layout_signature
    from rag_stack.cost_model.interconnect_topology import rago_device_topology

    cfg = config()
    devices, links = rago_device_topology(cfg["system"])
    representatives = native_device_orders(cfg)
    assert len(representatives) == 3
    all_signatures = {_layout_signature([list(order)], links) for order in itertools.permutations(devices)}
    retained = {_layout_signature([order.split(",")], links) for order in representatives}
    assert retained == all_signatures
    assert native_device_orders(config(topology=False)) == ["cuda:0,cuda:1,cuda:2,cuda:3"]


def test_exact_selected_device_order_and_widths_reach_materialized_layout():
    from rag_stack.performance_context import PerformanceContext
    from rag_stack.types import SystemConfig

    cfg = config()
    context = PerformanceContext.__new__(PerformanceContext)
    context.config = cfg
    context.hardware = SystemConfig(num_cores=8)
    for order in native_device_orders(cfg):
        preferences = point(cfg)
        preferences["device_order"] = order
        original = deepcopy(preferences)
        system = context.resolve_trial_system_config({"system": preferences}, resolved(cfg))
        layout = system["layout"]
        contract = system["deployment_contract"]
        stages = layout["performance_stages"]
        assert stages["generator_prefill"]["devices"] == order.split(",")
        assert stages["generator_decode"]["devices"] == order.split(",")
        assert stages["semantic_retrieval_encode"]["devices"] == order.split(",")[:2]
        assert stages["semantic_retrieval_encode"]["replicas"] == 2
        assert layout["total_gpu_slots"] == 4
        assert preferences == original
        assert contract["contract"] == CONTRACT
        assert contract["coordinates"] == {key: value for key, value in preferences.items() if key not in {"batch_size_request", "batch_size_decode"}}
        assert "distance" not in contract and "feasible_deployments" not in contract


def test_small_unified_expansion_shares_its_two_roles_and_rotates_other_riders():
    cfg = config()
    preferences = point(cfg, expansion=True)
    dims, _ = resolve_native_deployment(cfg, resolved(cfg, expansion=True), preferences)
    stages = dims["candidate_system_layout"]["performance_stages"]
    assert stages["query_expansion_prefill"]["devices"] == ["cuda:0"]
    assert stages["query_expansion_decode"]["devices"] == ["cuda:0"]
    assert stages["semantic_retrieval_encode"]["devices"] == ["cuda:1", "cuda:2"]


def test_disaggregated_groups_use_exact_disjoint_slices_and_total_budget():
    cfg = config()
    preferences = point(cfg)
    preferences.update(num_gpus_semantic_retrieval_encode=1,
        num_gpus_generator_prefill=1, num_gpus_generator_decode=2,
        cut_after_semantic_retrieval_encode=1, cut_after_semantic_retrieval_vectorsearch=1,
        cut_after_generator_prefill=1, device_order=native_device_orders(cfg)[-1])
    order = preferences["device_order"].split(",")
    dims, _ = resolve_native_deployment(cfg, resolved(cfg), preferences)
    layout = dims["candidate_system_layout"]
    stages = layout["performance_stages"]
    assert layout["engines"]["generator"]["pd_serving"] == "disagg_pd"
    assert stages["semantic_retrieval_encode"]["devices"] == order[:1]
    assert stages["generator_prefill"]["devices"] == order[1:2]
    assert stages["generator_decode"]["devices"] == order[2:]
    assert layout["total_gpu_slots"] == 4


@pytest.mark.parametrize("cut", [0, 1])
def test_one_retrieval_boundary_decodes_both_physical_cuts_without_arm_mutation(cut):
    cfg = config()
    explicit = point(cfg)
    explicit.update(num_gpus_semantic_retrieval_encode=1,
                    num_gpus_generator_prefill=2, num_gpus_generator_decode=2,
                    cut_after_semantic_retrieval_encode=cut,
                    cut_after_semantic_retrieval_vectorsearch=cut)
    expected, _ = resolve_native_deployment(cfg, resolved(cfg), explicit)
    compact = deepcopy(explicit)
    compact.pop("cut_after_semantic_retrieval_encode")
    before = deepcopy(compact)
    actual, contract = resolve_native_deployment(cfg, resolved(cfg), compact)
    assert compact == before
    assert actual == expected
    assert contract["derived_coordinates"] == {"cut_after_semantic_retrieval_encode": cut}
    assert contract["coordinates"]["cut_after_semantic_retrieval_encode"] == cut
    assert contract["coordinates"]["cut_after_semantic_retrieval_vectorsearch"] == cut
    assert set(CUT_ALIASES) == {"cut_after_semantic_retrieval_encode"}
    conflicting = dict(compact, cut_after_semantic_retrieval_encode=1 - cut)
    with pytest.raises(ValueError, match="Redundant retrieval cut.*must equal"):
        resolve_native_deployment(cfg, resolved(cfg), conflicting)


@pytest.mark.parametrize("kind", ["disabled_count", "disabled_pp", "disabled_cut", "missing_disabled",
                                  "unified_width", "unified_pp", "budget", "batch", "fake_order", "unknown"])
def test_invalid_coordinates_fail_without_repair(kind):
    cfg = config()
    preferences = point(cfg)
    if kind == "disabled_count":
        preferences["num_gpus_query_expansion_prefill"] = 1
    elif kind == "disabled_pp":
        preferences["pipeline_parallel_query_expansion_prefill"] = 1
    elif kind == "disabled_cut":
        preferences["cut_after_query_expansion_prefill"] = 1
    elif kind == "missing_disabled":
        preferences.pop("num_gpus_query_expansion_prefill")
    elif kind == "unified_width":
        preferences["num_gpus_generator_prefill"] = 2
    elif kind == "unified_pp":
        preferences["pipeline_parallel_generator_prefill"] = 2
    elif kind == "budget":
        preferences.update(cut_after_semantic_retrieval_encode=1,
                           cut_after_semantic_retrieval_vectorsearch=1)
    elif kind == "batch":
        preferences.update(batch_size_request=4, batch_size_decode=1)
    elif kind == "fake_order":
        preferences["device_order"] = "layout_3"
    else:
        preferences["active_generator_prefill"] = "on"
    original = deepcopy(preferences)
    with pytest.raises(ValueError):
        resolve_native_deployment(cfg, resolved(cfg), preferences)
    assert preferences == original


def test_timeout_search_requires_explicit_selection_instead_of_taking_first_value():
    cfg = config()
    cfg["system"]["system_design_space"]["dynamic_batch_timeout_s"] = [0.002, 0.01, 0.05]
    preferences = point(cfg)
    original = deepcopy(preferences)
    with pytest.raises(ValueError, match="Missing selected system parameter dynamic_batch_timeout_s"):
        resolve_native_deployment(cfg, resolved(cfg), preferences)
    assert preferences == original


def test_fixed_timeout_remains_a_scalar_runtime_default():
    cfg = config()
    preferences = point(cfg)
    dims, _ = resolve_native_deployment(cfg, resolved(cfg), preferences)
    assert dims["dynamic_batch_timeout_s"] == 0.002
    assert "dynamic_batch_timeout_s" not in preferences
