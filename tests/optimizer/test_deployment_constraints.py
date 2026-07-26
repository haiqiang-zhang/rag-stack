"""Exhaustive small-domain checks of deployment algebra, with no model imports."""

import importlib.util
from itertools import product
from pathlib import Path
import subprocess
import sys

import pytest


# Loading the leaf module directly keeps this algebra test independent of the
# host package's environment/bootstrap and any optimizer or model dependencies.
_MODULE_PATH = Path(__file__).resolve().parents[2] / "rag_stack/search_space/deployment_constraints.py"
_SPEC = importlib.util.spec_from_file_location("_deployment_constraints_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
compile_budget_constraints = _MODULE.compile_budget_constraints
compile_structural_constraints = _MODULE.compile_structural_constraints
compile_parallel_constraints = _MODULE.compile_parallel_constraints


@pytest.fixture(scope="module", autouse=True)
def cpu_optimizer_with_fake_clients():
    """Override the optimizer suite fixture: these tests do not import Torch."""
    yield


def accepts(constraints, values):
    return all(constraint.satisfies(values) for constraint in constraints)


def group_footprint(widths, cuts):
    footprint, largest = 0, 0
    for index, width in enumerate(widths):
        largest = max(largest, width)
        if index == len(widths) - 1 or cuts[index]:
            footprint += largest
            largest = 0
    return footprint


@pytest.mark.parametrize("stages", [3, 4, 5])
def test_budget_is_exact_for_every_small_allocation_and_partition(stages):
    names = [f"gpu_{index}" for index in range(stages)]
    cut_names = [f"cut_{index}" for index in range(stages - 1)]
    constraints = compile_budget_constraints(names, cut_names, 4)
    assert all(set(constraint.coefficients) <= set(names + cut_names) for constraint in constraints)
    for widths in product((0, 1, 2, 4), repeat=stages):
        for cuts in product((0, 1), repeat=stages - 1):
            values = dict(zip(names, widths)) | dict(zip(cut_names, cuts))
            assert accepts(constraints, values) == (group_footprint(widths, cuts) <= 4), (widths, cuts)


def test_cpu_slots_do_not_consume_gpu_capacity():
    constraints = compile_budget_constraints(["encode", None, "prefill", "decode"], ["a", "b", "c"], 4)
    for widths in product((0, 1, 2, 4), repeat=3):
        expanded = (widths[0], 0, *widths[1:])
        for cuts in product((0, 1), repeat=3):
            values = dict(zip(("encode", "prefill", "decode"), widths)) | dict(zip(("a", "b", "c"), cuts))
            assert accepts(constraints, values) == (group_footprint(expanded, cuts) <= 4)


def test_budget_relaxation_uses_declared_stage_cap():
    constraints = compile_budget_constraints(["first", "second", "third"], ["a", "b"], 3, max_stage_gpus=4)
    for widths in product((0, 1, 2, 4), repeat=3):
        for cuts in product((0, 1), repeat=2):
            values = dict(zip(("first", "second", "third"), widths)) | dict(zip(("a", "b"), cuts))
            assert accepts(constraints, values) == (group_footprint(widths, cuts) <= 3)


def test_budget_allows_tied_width_parameters_and_is_deterministic():
    arguments = (["engine", "engine", "encoder"], ["a", "b"], 4)
    constraints = compile_budget_constraints(*arguments)
    assert constraints == compile_budget_constraints(*arguments)
    signatures = {(tuple(constraint.coefficients.items()), constraint.bound) for constraint in constraints}
    assert len(signatures) == len(constraints)
    for engine, encoder, a, b in product((0, 1, 2, 4), (0, 1, 2, 4), (0, 1), (0, 1)):
        values = {"engine": engine, "encoder": encoder, "a": a, "b": b}
        assert accepts(constraints, values) == (group_footprint((engine, engine, encoder), (a, b)) <= 4)


def test_budget_subset_guards_strengthen_the_continuous_relaxation():
    constraints = compile_budget_constraints(["first", "second", "third"], ["a", "b"], 4)
    fractional = {"first": 4, "second": 4, "third": 0, "a": 0.5, "b": 0.5}
    # Previously the two-group constraints depended on both cuts. The guard
    # for the first two slots now depends only on their separating cut a.
    previous = [
        _MODULE.LinearConstraintSpec({name: 1}, 4)
        for name in ("first", "second", "third")
    ] + [
        _MODULE.LinearConstraintSpec({"first": 1, "second": 1, "a": 4, "b": -4}, 8),
        _MODULE.LinearConstraintSpec({"first": 1, "third": 1, "a": 4, "b": -4}, 8),
        _MODULE.LinearConstraintSpec({"first": 1, "third": 1, "a": -4, "b": 4}, 8),
        _MODULE.LinearConstraintSpec({"second": 1, "third": 1, "a": -4, "b": 4}, 8),
        _MODULE.LinearConstraintSpec({"first": 1, "second": 1, "third": 1, "a": 8, "b": 8}, 20),
    ]
    assert accepts(previous, fractional)
    assert not accepts(constraints, fractional)


def test_budget_single_slot_is_constrained_when_stage_cap_exceeds_total():
    constraints = compile_budget_constraints([None, "engine", None], ["a", "b"], 3, max_stage_gpus=4)
    assert constraints == (_MODULE.LinearConstraintSpec({"engine": 1}, 3),)
    for width, a, b in product((0, 1, 2, 4), (0, 1), (0, 1)):
        assert accepts(constraints, {"engine": width, "a": a, "b": b}) == (width <= 3)


_STAGES = (
    "query_expansion_prefill", "query_expansion_decode", "encode", "retrieval",
    "passage_reranker", "passage_compressor_prefill", "prefill", "decode",
)
_CONTROLS = {
    "query_expansion_prefill": "qe", "query_expansion_decode": "qe",
    "passage_reranker": "reranker", "passage_compressor_prefill": "compressor",
}


@pytest.mark.parametrize("policies,allow_decode", [
    (("collocated", "disaggregated"), True),
    (("collocated",), True),
    (("disaggregated",), True),
    (("collocated",), False),
])
def test_structural_constraints_match_every_rago_paper_stage_pattern(policies, allow_decode):
    from rago.deployment_geometry import placement_strategies

    cut_names = [f"cut_{index}" for index in range(len(_STAGES) - 1)]
    constraints = compile_structural_constraints(
        _STAGES, cut_names, _CONTROLS, placement_policies=policies,
        allow_decode_collocation=allow_decode,
    )
    assert all(set(constraint.coefficients) <= set(cut_names) | {"qe", "reranker", "compressor"}
               for constraint in constraints)
    for activity in product((0, 1), repeat=3):
        controls = dict(zip(("qe", "reranker", "compressor"), activity))
        active = [stage for stage in _STAGES if stage not in _CONTROLS or controls[_CONTROLS[stage]]]
        allowed_groups = {
            tuple(tuple(group) for group in groups)
            for policy in policies
            for groups in placement_strategies(
                active, placement_policy=policy, min_num_chips=1, max_num_chips=4,
                max_num_chips_per_stage=4, allow_decode_collocation=allow_decode,
            )
        }
        for cuts in product((0, 1), repeat=len(cut_names)):
            actual_groups = [[]]
            canonical = True
            for index, stage in enumerate(_STAGES):
                if stage not in active:
                    canonical &= index == len(cuts) or cuts[index] == 0
                    continue
                actual_groups[-1].append(stage)
                if index < len(cuts) and cuts[index]:
                    actual_groups.append([])
            expected = canonical and tuple(tuple(group) for group in actual_groups) in allowed_groups
            assert accepts(constraints, controls | dict(zip(cut_names, cuts))) == expected, (activity, cuts)


def test_structural_constraints_reject_cut_after_last_active_stage():
    constraints = compile_structural_constraints(
        ("prefill", "decode", "optional"), ("a", "b"), {"optional": "enabled"},
    )
    assert accepts(constraints, {"enabled": 0, "a": 0, "b": 0})
    assert not accepts(constraints, {"enabled": 0, "a": 0, "b": 1})


def test_forbidden_cube_constraints_are_exact_for_every_three_bit_truth_table():
    names = ("a", "b", "c")
    patterns = list(product((0, 1), repeat=len(names)))
    for membership in product((0, 1), repeat=len(patterns)):
        forbidden = [pattern for pattern, included in zip(patterns, membership) if included]
        constraints = _MODULE._forbidden_cube_constraints(names, forbidden)
        cubes = _MODULE._maximal_forbidden_cubes(forbidden, len(names))
        assert cubes == _MODULE._maximal_forbidden_cubes(list(reversed(forbidden)), len(names))
        for pattern in patterns:
            assert accepts(constraints, dict(zip(names, pattern))) == (pattern not in forbidden)
        for value, mask in cubes:
            covered = [pattern for pattern in patterns
                       if all(not mask & (1 << index) or bit == bool(value & (1 << index))
                              for index, bit in enumerate(pattern))]
            assert covered and all(pattern in forbidden for pattern in covered)
            # Every surviving cube is maximal: freeing any fixed bit would
            # include at least one allowed assignment.
            for index in range(len(names)):
                if not mask & (1 << index):
                    continue
                larger_mask = mask ^ (1 << index)
                assert any(pattern not in forbidden and all(
                    not larger_mask & (1 << position) or bit == bool(value & (1 << position))
                    for position, bit in enumerate(pattern)
                ) for pattern in patterns)


def test_forbidden_cube_merging_strengthens_the_continuous_relaxation():
    names = ("a", "b", "irrelevant")
    forbidden = [(1, 1, 0), (1, 1, 1)]
    constraints = _MODULE._forbidden_cube_constraints(names, forbidden)
    assert constraints == (_MODULE.LinearConstraintSpec({"a": 1, "b": 1}, 1),)
    relaxed = {"a": 0.75, "b": 0.75, "irrelevant": 0.5}
    original = [_MODULE.LinearConstraintSpec(
        {name: 1 if bit else -1 for name, bit in zip(names, pattern)}, sum(pattern) - 1,
    ) for pattern in forbidden]
    assert accepts(original, relaxed)
    assert not accepts(constraints, relaxed)


def test_paper_structural_constraints_use_fewer_cubes_than_forbidden_assignments():
    cut_names = [f"cut_{index}" for index in range(len(_STAGES) - 1)]
    constraints = compile_structural_constraints(_STAGES, cut_names, _CONTROLS)
    # The original complete-pattern formulation needed 903 inequalities for
    # this exact paper domain. Cube merging must avoid that representation.
    assert 0 < len(constraints) < 903
    assert any(len(constraint.coefficients) < len(cut_names) + 3 for constraint in constraints)
    assert constraints == compile_structural_constraints(_STAGES, cut_names, _CONTROLS)


@pytest.mark.parametrize("optional", [False, True])
def test_parallel_constraints_match_unified_and_split_engine_contract(optional):
    constraints = compile_parallel_constraints("pre", "dec", "pre_pp", "dec_pp", "split",
                                               enabled_name="enabled" if optional else None)
    widths = (0, 1, 2, 4) if optional else (1, 2, 4)
    pp_values = (0, 1, 2, 4) if optional else (1, 2, 4)
    for pre, dec, pre_pp, dec_pp, split in product(widths, widths, pp_values, pp_values, (0, 1)):
        for enabled in ((0, 1) if optional else (1,)):
            values = {"pre": pre, "dec": dec, "pre_pp": pre_pp, "dec_pp": dec_pp, "split": split, "enabled": enabled}
            if not enabled:
                expected = pre == dec == pre_pp == dec_pp == split == 0
            else:
                expected = pre > 0 and dec > 0 and 1 <= pre_pp <= pre and 1 <= dec_pp <= dec
                expected &= (pre_pp == dec_pp == 1) if split else (pre == dec and pre_pp == dec_pp)
            assert accepts(constraints, values) == expected, values


@pytest.mark.parametrize("args,kwargs", [
    (([], [], 4), {}),
    ((["a", "b"], [], 4), {}),
    ((["a", "b"], ["a"], 4), {}),
    ((["a"], [], 0), {}),
    ((["a"], [], 4), {"max_stage_gpus": 0}),
])
def test_invalid_budget_contracts_fail_explicitly(args, kwargs):
    with pytest.raises(ValueError):
        compile_budget_constraints(*args, **kwargs)


def test_algebra_suite_never_imports_torch_or_ax():
    # Run in a fresh interpreter so this remains valid when other test modules
    # have legitimately imported CPU Torch during a larger test invocation.
    script = """
import builtins
import importlib.util
import sys

original_import = builtins.__import__
def pure_import(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'ax', 'botorch', 'numpy', 'transformers', 'vllm'}:
        raise AssertionError('Deployment algebra imported a model dependency: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = pure_import
spec = importlib.util.spec_from_file_location('pure_deployment_algebra', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.compile_budget_constraints(['pre', 'dec'], ['split'], 4)
module.compile_structural_constraints(['prefill', 'decode'], ['split'])
module.compile_parallel_constraints('pre', 'dec', 'pre_pp', 'dec_pp', 'split')
assert 'torch' not in sys.modules
assert 'ax' not in sys.modules
"""
    completed = subprocess.run([sys.executable, "-c", script, str(_MODULE_PATH)],
                               capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr
