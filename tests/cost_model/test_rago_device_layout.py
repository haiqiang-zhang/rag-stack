import itertools

import pytest

from rago.config import PhysicalMapping, enumerate_concrete_device_mappings


DEVICES = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
LINKS = {
    tuple(sorted((left, right))): (
        (300.0, 0.4)
        if {left, right} in ({"cuda:0", "cuda:1"}, {"cuda:2", "cuda:3"})
        else (54.0, 1.0)
    )
    for index, left in enumerate(DEVICES)
    for right in DEVICES[index + 1:]
}


def _pair_kind(devices):
    return LINKS[tuple(sorted(devices))][0]


def test_rago_enumerates_same_pair_and_cross_pair_2_plus_2_layouts():
    mapping = PhysicalMapping(
        num_chips={"prefill": 2, "decode": 2, "e2e": 4},
        collocation_strategy=[["prefill"], ["decode"]],
        placement_policy="disaggregated",
    )

    layouts = enumerate_concrete_device_mappings(
        mapping,
        available_devices=DEVICES,
        device_links=LINKS,
    )

    kinds = {
        tuple(_pair_kind(layout.stage_devices[stage]) for stage in ("prefill", "decode"))
        for layout in layouts
    }
    assert (300.0, 300.0) in kinds
    assert (54.0, 54.0) in kinds
    assert len({layout.device_layout_id for layout in layouts}) == len(layouts)


def test_rago_preserves_topology_distinct_tp4_rank_orders():
    mapping = PhysicalMapping(
        num_chips={"prefill": 4, "decode": 4, "e2e": 4},
        collocation_strategy=[["prefill", "decode"]],
        placement_policy="collocated",
    )

    layouts = enumerate_concrete_device_mappings(
        mapping,
        available_devices=DEVICES,
        device_links=LINKS,
    )

    orders = {tuple(layout.stage_devices["prefill"]) for layout in layouts}
    assert tuple(DEVICES) in orders
    assert ("cuda:0", "cuda:2", "cuda:1", "cuda:3") in orders
    assert all(
        layout.stage_devices["prefill"] == layout.stage_devices["decode"]
        for layout in layouts
    )


def test_rago_fixed_mapping_keeps_exact_resolved_devices():
    mapping = PhysicalMapping(
        num_chips={"prefill": 2, "decode": 2, "e2e": 2},
        collocation_strategy=[["prefill", "decode"]],
        placement_policy="collocated",
        available_devices=DEVICES,
        resource_group_devices=[["cuda:1", "cuda:2"]],
        stage_devices={
            "prefill": ["cuda:1", "cuda:2"],
            "decode": ["cuda:1", "cuda:2"],
        },
        device_layout_id="fixed_resolved",
    )

    layouts = enumerate_concrete_device_mappings(
        mapping,
        available_devices=DEVICES,
        device_links=LINKS,
    )

    assert layouts == [mapping]
    assert layouts[0].stage_devices["prefill"] == ["cuda:1", "cuda:2"]


def test_rago_balances_small_riders_within_a_larger_group():
    mapping = PhysicalMapping(
        num_chips={"rider_a": 1, "rider_b": 1, "engine": 2, "e2e": 2},
        collocation_strategy=[["rider_a", "rider_b", "engine"]],
        placement_policy="collocated",
    )

    layout = enumerate_concrete_device_mappings(
        mapping,
        available_devices=DEVICES[:2],
        device_links={tuple(sorted(DEVICES[:2])): (300.0, 0.4)},
    )[0]

    assert layout.stage_devices["rider_a"] == ["cuda:0"]
    assert layout.stage_devices["rider_b"] == ["cuda:1"]
    assert layout.stage_devices["engine"] == ["cuda:0", "cuda:1"]


def test_rago_canonical_rider_balance_matches_measured_resolver():
    """Rider assignment is a canonical policy, not another search axis."""
    from rag_stack.search_space.placement import derive_layout

    rago_layout = enumerate_concrete_device_mappings(
        PhysicalMapping(
            num_chips={
                "encode": 1,
                "passage_reranker": 1,
                "prefill": 2,
                "decode": 2,
                "e2e": 2,
            },
            collocation_strategy=[[
                "encode", "passage_reranker", "prefill", "decode",
            ]],
            placement_policy="collocated",
        ),
        available_devices=DEVICES[:2],
        device_links={tuple(sorted(DEVICES[:2])): (300.0, 0.4)},
    )[0]
    measured_layout = derive_layout(
        [
            "semantic_retrieval_encode",
            "passage_reranker",
            "generator_prefill",
            "generator_decode",
        ],
        {
            "cut_after_semantic_retrieval_encode": 0,
            "cut_after_passage_reranker": 0,
            "cut_after_generator_prefill": 0,
        },
        {
            "semantic_retrieval": 1,
            "passage_reranker": 1,
            "generator": 2,
        },
        DEVICES[:2],
    )

    assert rago_layout.stage_devices["encode"] == measured_layout["engines"][
        "semantic_retrieval"
    ]["devices"]
    assert rago_layout.stage_devices["passage_reranker"] == measured_layout[
        "engines"
    ]["passage_reranker"]["devices"]
    assert rago_layout.stage_devices["prefill"] == measured_layout["engines"][
        "generator"
    ]["devices"]
    assert rago_layout.stage_devices["decode"] == measured_layout["engines"][
        "generator"
    ]["devices"]


def test_rag_stack_fixed_adapter_preserves_resolved_cross_pair_order():
    from rag_stack.cost_model.rago_adapter import to_rago_physical_mapping

    mapping = PhysicalMapping(
        num_chips={
            "generator_prefill": 2,
            "generator_decode": 2,
        },
        collocation_strategy=[["generator_prefill", "generator_decode"]],
        placement_policy="collocated",
    )
    system = {
        "hardware": {"available_gpus": DEVICES},
        "layout": {
            "performance_stages": {
                "generator_prefill": {
                    "kind": "gpu", "devices": ["cuda:1", "cuda:2"],
                },
                "generator_decode": {
                    "kind": "gpu", "devices": ["cuda:1", "cuda:2"],
                },
            }
        },
    }

    converted = to_rago_physical_mapping(mapping, system_config=system)

    assert converted.available_devices == DEVICES
    assert converted.stage_devices == {
        "prefill": ["cuda:1", "cuda:2"],
        "decode": ["cuda:1", "cuda:2"],
    }
    assert converted.resource_group_devices == [["cuda:1", "cuda:2"]]
    assert converted.device_layout_id == "fixed_resolved"


def test_shared_geometry_matches_independent_brute_force_chip_budget():
    from rago.deployment_geometry import enumerate_hardware_mappings
    stages = ["encode", "retrieval", "prefill", "decode"]
    groups = [["encode", "retrieval", "prefill"], ["decode"]]
    actual = enumerate_hardware_mappings(stages=stages,
        allowed_num_chips={s: [1, 2, 4] for s in stages if s != "retrieval"},
        min_num_chips=4, max_num_chips=4, max_num_chips_per_stage=4,
        num_chips_per_server=4, placement_policy="collocated", independent_stage_widths=False,
        collocation_strategy=groups, available_devices=[f"cuda:{i}" for i in range(4)])
    expected = {(left, right) for left, right in itertools.product([1, 2, 4], repeat=2) if left + right == 4}
    assert {(m.num_chips["encode"], m.num_chips["decode"]) for m in actual} == expected
    assert all(m.num_chips["encode"] == m.num_chips["prefill"] for m in actual)


@pytest.mark.parametrize("policy", ["collocated", "disaggregated"])
def test_rago_sweep_uses_shared_geometry(policy):
    from types import SimpleNamespace
    import pandas as pd
    from rago.rago_sweep import RAGSweep
    from rago.deployment_geometry import enumerate_hardware_mappings, placement_strategies

    stages = ["encode", "retrieval", "prefill", "decode"]
    devices = [f"cuda:{i}" for i in range(4)]
    counts = {stage: [1, 2, 4] for stage in stages if stage != "retrieval"}
    sweep = SimpleNamespace(stages=stages, num_chips_per_server=4,
        sweep_df={stage: pd.DataFrame({"num_chips": [1, 2, 4]}) for stage in counts},
        scale_up_performance_to_more_chips=lambda *args, **kwargs: None,
        _device_inventory=lambda maximum: devices, device_links={},
        max_device_layouts_per_mapping=64)
    sweep.sweep_df["retrieval"] = pd.DataFrame({"num_servers": [1]})
    def signature(mappings):
        return [(m.num_chips, m.collocation_strategy, m.stage_devices,
            m.resource_group_devices, m.device_layout_id) for m in mappings]
    for groups in placement_strategies(stages, placement_policy=policy,
            min_num_chips=4, max_num_chips=4, max_num_chips_per_stage=4):
        actual = RAGSweep.run_sweep_get_hardware_mappings(sweep,
            min_num_chips=4, max_num_chips=4, max_num_chips_per_stage=4,
            placement_policy=policy, collocation_strategy=groups)
        expected = enumerate_hardware_mappings(stages=stages,
            allowed_num_chips=counts, min_num_chips=4, max_num_chips=4,
            max_num_chips_per_stage=4, num_chips_per_server=4,
            placement_policy=policy, collocation_strategy=groups,
            available_devices=devices)
        assert signature(actual) == signature(expected)


def test_small_unified_engine_uses_identical_rider_devices_for_both_roles():
    from rago.deployment_geometry import enumerate_hardware_mappings
    mappings = enumerate_hardware_mappings(
        stages=["encode", "prefill", "decode"],
        allowed_num_chips={"encode": [4], "prefill": [2], "decode": [2]},
        min_num_chips=4, max_num_chips=4, max_num_chips_per_stage=4,
        num_chips_per_server=4, placement_policy="collocated",
        collocation_strategy=[["encode", "prefill", "decode"]],
        available_devices=[f"cuda:{i}" for i in range(4)],
    )
    assert len(mappings) == 1
    mapping = mappings[0]
    assert len(mapping.stage_devices["encode"]) == 4
    assert len(mapping.stage_devices["prefill"]) == 2
    assert mapping.stage_devices["prefill"] == mapping.stage_devices["decode"]


@pytest.mark.parametrize("groups", [[["encode", "prefill", "decode"]], [["encode", "prefill"], ["decode"]]])
def test_independent_gpu_allocations_match_brute_force_budget(groups):
    from rago.deployment_geometry import enumerate_hardware_mappings
    expected = set()
    for encoder, prefill, decode in itertools.product((1, 2, 4), repeat=3):
        if len(groups) == 1:
            if prefill != decode:
                continue
            required = max(encoder, prefill)
        else:
            required = max(encoder, prefill) + decode
        if required <= 4:
            expected.add((encoder, prefill, decode))
    mappings = enumerate_hardware_mappings(
        stages=["encode", "prefill", "decode"],
        allowed_num_chips={s: [1, 2, 4] for s in ("encode", "prefill", "decode")},
        min_num_chips=1, max_num_chips=4, max_num_chips_per_stage=4,
        num_chips_per_server=4, placement_policy="collocated",
        collocation_strategy=groups, available_devices=[f"cuda:{i}" for i in range(4)],
    )
    actual = {tuple(m.num_chips[s] for s in ("encode", "prefill", "decode")) for m in mappings}
    assert actual == expected
