"""Native Ax Sobol must enforce constraints on actual, nonuniform choice values."""

from copy import deepcopy
from itertools import product

import pytest
import torch

from ax.adapter.registry import Cont_X_trans, Generators
from ax.adapter.transforms.choice_encode import OrderedChoiceToIntegerRange
from ax.adapter.transforms.unit_x import UnitX
from ax.core.observation import ObservationFeatures
from ax.core.parameter import ChoiceParameter, ParameterType, RangeParameter
from ax.core.parameter_constraint import ParameterConstraint
from ax.core.search_space import SearchSpace
from ax.generation_strategy.generation_strategy import GenerationStrategy
from ax.generation_strategy.generation_node import GenerationStep
from ax.service.ax_client import AxClient, ObjectiveProperties

from rag_stack.search_space.native_ax_transforms import (
    FastUnitX, PhysicalOrderedChoiceToIntegerRange, native_sobol_transforms,
)
from rag_stack.search_space.ax_linear_constraint import NativeLinearConstraint


@pytest.fixture(scope="module", autouse=True)
def cpu_optimizer_with_fake_clients():
    def forbidden(*args, **kwargs):
        raise AssertionError("Search-space transform tests cannot probe or initialize CUDA")

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUDA_VISIBLE_DEVICES", "")
        patch.setattr(torch.cuda, "device_count", lambda: 0)
        patch.setattr(torch.cuda, "is_available", lambda: False)
        patch.setattr(torch.cuda, "init", forbidden)
        patch.setattr(torch.cuda, "_lazy_init", forbidden)
        patch.setattr(torch._C, "_cuda_init", forbidden)
        yield


def choice(name, values, *, kind=ParameterType.INT, ordered=True):
    return ChoiceParameter(name=name, parameter_type=kind, values=values,
                           is_ordered=ordered, sort_values=ordered, log_scale=False)


def space():
    return SearchSpace(
        parameters=[choice("x", [1, 2, 4]), choice("y", [1, 2, 4]),
                    choice("unconstrained", [10, 100, 1000])],
        parameter_constraints=[ParameterConstraint("x + y <= 4")],
    )


def test_constrained_grids_remain_in_physical_units_and_others_keep_index_encoding():
    original = space()
    transform = PhysicalOrderedChoiceToIntegerRange(search_space=original)
    transformed = transform.transform_search_space(original.clone())
    assert isinstance(transformed["x"], RangeParameter)
    assert (transformed["x"].lower, transformed["x"].upper) == (1, 4)
    assert transformed["x"].parameter_type == ParameterType.FLOAT
    assert (transformed["unconstrained"].lower, transformed["unconstrained"].upper) == (0, 2)
    constraint = transformed.parameter_constraints[0]
    assert constraint.constraint_dict == {"x": 1.0, "y": 1.0}
    assert constraint.bound == 4
    assert not constraint.check({"x": 4, "y": 1})
    feature = ObservationFeatures(parameters={"x": 2, "y": 1, "unconstrained": 1000})
    transformed_features = transform.transform_observation_features([feature])
    assert transformed_features[0].parameters == {"x": 2, "y": 1, "unconstrained": 2}
    assert transform.untransform_observation_features(transformed_features)[0].parameters == {
        "x": 2, "y": 1, "unconstrained": 1000,
    }


def test_physical_inverse_rounds_only_to_declared_grid_without_repairing_constraints():
    transform = PhysicalOrderedChoiceToIntegerRange(search_space=space())
    features = [ObservationFeatures(parameters={"x": 3.8, "y": 1.1}),
                ObservationFeatures(parameters={"x": 3.0, "y": 1.8})]
    actual = [feature.parameters for feature in transform.untransform_observation_features(features)]
    assert actual == [{"x": 4, "y": 1}, {"x": 2, "y": 2}]
    # The first point is still infeasible. Rejection belongs to native Sobol;
    # this transform must never replace it with another deployment.
    assert not space().parameter_constraints[0].check(actual[0])


def test_unconstrained_ordered_choices_match_the_original_ax_transform():
    original = SearchSpace(parameters=[choice("number", [1, 2, 4]),
                                       choice("label", ["small", "large"], kind=ParameterType.STRING)])
    previous = OrderedChoiceToIntegerRange(search_space=original)
    current = PhysicalOrderedChoiceToIntegerRange(search_space=original)
    assert current.physical_grids == {}
    assert current.transform_search_space(original.clone()) == previous.transform_search_space(original.clone())
    for number, label in product((1, 2, 4), ("small", "large")):
        features = [ObservationFeatures(parameters={"number": number, "label": label})]
        assert current.transform_observation_features(deepcopy(features)) == previous.transform_observation_features(deepcopy(features))


def test_standard_sobol_transform_changes_are_limited_to_physical_grids_and_constraint_construction():
    actual = native_sobol_transforms()
    assert len(actual) == len(Cont_X_trans)
    assert [(before, after) for before, after in zip(Cont_X_trans, actual) if before is not after] == [
        (OrderedChoiceToIntegerRange, PhysicalOrderedChoiceToIntegerRange),
        (UnitX, FastUnitX),
    ]


def test_fast_unit_x_matches_native_bounds_constraints_and_observation_roundtrip():
    original = SearchSpace(
        parameters=[
            RangeParameter("x", ParameterType.FLOAT, lower=-2.0, upper=6.0),
            RangeParameter("y", ParameterType.FLOAT, lower=10.0, upper=20.0,
                           is_fidelity=True, target_value=18.0),
            RangeParameter("integer", ParameterType.INT, lower=1, upper=4),
            RangeParameter("logarithmic", ParameterType.FLOAT, lower=1.0,
                           upper=100.0, log_scale=True),
        ],
        parameter_constraints=[
            ParameterConstraint("2 * x - 3 * y + integer <= -7.5"),
            ParameterConstraint("-x + 2 * integer <= 4"),
        ],
    )
    native = UnitX(search_space=original)
    fast = FastUnitX(search_space=original)
    native_space = native.transform_search_space(original.clone())
    fast_space = fast.transform_search_space(original.clone())
    assert fast.bounds == native.bounds
    assert fast_space.parameters == native_space.parameters
    for actual, expected in zip(fast_space.parameter_constraints, native_space.parameter_constraints):
        assert isinstance(actual, NativeLinearConstraint)
        assert actual.constraint_dict == expected.constraint_dict
        assert actual.bound == expected.bound
    features = [ObservationFeatures(parameters={
        "x": 2.0, "y": 17.5, "integer": 2, "logarithmic": 10.0,
    })]
    native_features = native.transform_observation_features(deepcopy(features))
    fast_features = fast.transform_observation_features(deepcopy(features))
    assert fast_features == native_features
    assert fast.untransform_observation_features(fast_features) == features
    assert native.untransform_observation_features(native_features) == features


def test_fast_unit_x_uses_original_bounds_when_search_space_is_restricted():
    original = SearchSpace(parameters=[
        RangeParameter("x", ParameterType.FLOAT, lower=-4.0, upper=12.0),
        RangeParameter("y", ParameterType.FLOAT, lower=2.0, upper=6.0),
    ], parameter_constraints=[ParameterConstraint("x + 2 * y <= 10")])
    restricted = original.clone()
    restricted.parameters["x"].update_range(lower=0.0, upper=4.0)
    native_space = UnitX(search_space=original).transform_search_space(restricted.clone())
    fast_space = FastUnitX(search_space=original).transform_search_space(restricted.clone())
    assert fast_space.parameters == native_space.parameters
    for actual, expected in zip(fast_space.parameter_constraints, native_space.parameter_constraints):
        assert actual.constraint_dict == expected.constraint_dict
        assert actual.bound == expected.bound


@pytest.mark.parametrize("values,bound", [([1, 2, 4], 4), ([0.125, 0.5, 2.5], 1.0)])
def test_actual_ax_get_next_trial_reaches_every_legal_point_and_never_returns_invalid(values, bound):
    kind = ParameterType.INT if isinstance(values[0], int) else ParameterType.FLOAT
    original = SearchSpace(
        parameters=[choice("x", values, kind=kind), choice("y", values, kind=kind)],
        parameter_constraints=[ParameterConstraint(f"x + y <= {bound}")],
    )
    strategy = GenerationStrategy(steps=[GenerationStep(
        generator=Generators.SOBOL, num_trials=-1, should_deduplicate=True,
        generator_kwargs={"transforms": native_sobol_transforms()},
    )])
    client = AxClient(random_seed=43, generation_strategy=strategy, verbose_logging=False)
    client.create_experiment(
        parameters=[{"name": name, "type": "choice", "values": values, "is_ordered": True}
                    for name in ("x", "y")],
        objectives={"score": ObjectiveProperties(minimize=False)},
    )
    # Preserve the original ChoiceParameter metadata as well as its constraints;
    # the service dict parser can otherwise infer log scaling for numeric grids.
    client.experiment.search_space = original.clone()
    expected = {(x, y) for x, y in product(values, repeat=2) if x + y <= bound}
    actual = set()
    for _ in range(len(expected)):
        parameters, index = client.get_next_trial()
        original.validate_membership(parameters)
        actual.add((parameters["x"], parameters["y"]))
        client.complete_trial(index, raw_data={"score": 0.5})
    assert actual == expected


def test_nonfinite_physical_values_fail_explicitly():
    transform = PhysicalOrderedChoiceToIntegerRange(search_space=space())
    with pytest.raises(ValueError, match="Non-finite"):
        transform.untransform_observation_features([ObservationFeatures(parameters={"x": float("nan")})])
