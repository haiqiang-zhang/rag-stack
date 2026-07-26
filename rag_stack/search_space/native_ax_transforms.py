"""Keep native Ax Sobol constraints in the units of numeric choice values.

Ax's continuous Sobol transform chain normally replaces ordered choice values
with consecutive indices. A general linear parameter constraint is not
rewritten for a nonuniform grid such as ``[1, 2, 4]``. This transform preserves
physical coordinates for constrained numeric choices, then snaps to their
declared grid during the ordinary Ax round trip. Native Sobol still generates,
rejects infeasible rounded candidates, and deduplicates every proposal.
"""

from __future__ import annotations

import math

from ax.adapter.registry import Cont_X_trans
from ax.adapter.transforms.choice_encode import OrderedChoiceToIntegerRange
from ax.adapter.transforms.unit_x import UnitX
from ax.adapter.transforms.utils import construct_new_search_space
from ax.core.parameter import ChoiceParameter, ParameterType, RangeParameter
from ax.exceptions.core import UnsupportedError

from rag_stack.search_space.ax_linear_constraint import NativeLinearConstraint


class PhysicalOrderedChoiceToIntegerRange(OrderedChoiceToIntegerRange):
    """Preserve constrained numeric grids; retain Ax's other choice encodings.

    Constrained choices are relaxed to a floating-point interval in their
    original units, even for integer grids. They are discretized directly to
    original values in ``untransform_observation_features``. Using a float
    interval avoids an additional integer-rounding pass over values that may
    not belong to the original grid. The returned original value retains its
    declared int/float type.
    """

    def __init__(self, search_space=None, experiment_data=None, adapter=None, config=None):
        constrained = {
            name
            for constraint in (search_space.parameter_constraints if search_space is not None else [])
            for name in constraint.constraint_dict
        }
        self.physical_grids = {
            name: tuple(parameter.values)
            for name, parameter in (search_space.parameters.items() if search_space is not None else [])
            if name in constrained and isinstance(parameter, ChoiceParameter)
            and parameter.is_numeric and parameter.is_ordered and not parameter.is_task
        }
        super().__init__(search_space=search_space, experiment_data=experiment_data,
                         adapter=adapter, config=config)

    def _should_encode(self, p):
        if p.name in self.physical_grids:
            return False
        return super()._should_encode(p)

    def transform_search_space(self, search_space):
        transformed = super().transform_search_space(search_space)
        parameters = {}
        for name, parameter in transformed.parameters.items():
            if name not in self.physical_grids:
                parameters[name] = parameter
                continue
            if not isinstance(parameter, ChoiceParameter):
                raise ValueError(f"Expected the original numeric choice for {name}")
            if parameter.is_hierarchical:
                raise UnsupportedError("Ax Cast must flatten hierarchical choices before physical relaxation")
            if parameter.is_fidelity:
                raise UnsupportedError("Constrained fidelity choices are not supported by physical relaxation")
            original = self.physical_grids[name]
            try:
                positions = [original.index(value) for value in parameter.values]
            except ValueError as exc:
                raise ValueError(f"Unknown physical choice value for {name}") from exc
            if positions != list(range(min(positions), max(positions) + 1)):
                raise ValueError(f"A restricted physical grid for {name} must be a contiguous subset")
            parameters[name] = RangeParameter(
                name=name, parameter_type=ParameterType.FLOAT,
                lower=float(min(parameter.values)), upper=float(max(parameter.values)),
            )
        return construct_new_search_space(
            search_space=transformed,
            parameters=list(parameters.values()),
            parameter_constraints=[constraint.clone_with_transformed_parameters(parameters)
                                   for constraint in transformed.parameter_constraints],
        )

    def untransform_observation_features(self, observation_features):
        features = super().untransform_observation_features(observation_features)
        for feature in features:
            for name, grid in self.physical_grids.items():
                if name not in feature.parameters:
                    continue
                value = float(feature.parameters[name])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite value for physical choice {name}")
                # Ordered numeric choices are sorted; exact ties use the lower
                # declared value. This is grid rounding, not feasibility repair.
                feature.parameters[name] = min(grid, key=lambda candidate: abs(candidate - value))
        return features


class FastUnitX(UnitX):
    """Use Ax's unit-interval algebra without reparsing symbolic constraints.

    Only constraint construction changes: bounds, target values, observation
    transforms, and the inequality coefficients are identical to ``UnitX``.
    Large deployment spaces contain many linear inequalities; constructing
    them from coefficients avoids repeated symbolic parsing on every proposal.
    """

    def transform_search_space(self, search_space):
        for name, parameter in search_space.parameters.items():
            bounds = self.bounds.get(name)
            if bounds is None or not isinstance(parameter, RangeParameter):
                continue
            parameter.update_range(
                lower=self._normalize_value(value=parameter.lower, bounds=bounds),
                upper=self._normalize_value(value=parameter.upper, bounds=bounds),
            )
            if parameter.target_value is not None:
                parameter._target_value = self._normalize_value(
                    value=parameter.target_value, bounds=bounds,
                )
        constraints = []
        for constraint in search_space.parameter_constraints:
            coefficients = {}
            bound = float(constraint.bound)
            for name, weight in constraint.constraint_dict.items():
                if name in self.bounds:
                    lower, upper = self.bounds[name]
                    coefficients[name] = weight * (upper - lower)
                    bound -= weight * lower
                else:
                    coefficients[name] = weight
            constraints.append(NativeLinearConstraint.from_coefficients(coefficients, bound))
        search_space.set_parameter_constraints(constraints)
        return search_space


def native_sobol_transforms():
    """Return native Ax transforms with physical grids and faster linear algebra."""
    if Cont_X_trans.count(OrderedChoiceToIntegerRange) != 1:
        raise RuntimeError("Unsupported Ax Sobol transform chain: expected one ordered-choice transform")
    if Cont_X_trans.count(UnitX) != 1:
        raise RuntimeError("Unsupported Ax Sobol transform chain: expected one unit-interval transform")
    replacements = {OrderedChoiceToIntegerRange: PhysicalOrderedChoiceToIntegerRange,
                    UnitX: FastUnitX}
    return [replacements.get(transform, transform) for transform in Cont_X_trans]
