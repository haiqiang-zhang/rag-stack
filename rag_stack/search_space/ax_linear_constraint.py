"""Efficient copies of already compiled Ax linear inequalities.

Ax's string constructor parses with SymPy, and its default ``clone`` reparses
that string on every search-space transform. A deployment contract can contain
thousands of inequalities, so repeating symbolic parsing dominates generation.
This subclass retains Ax's checks, bound property, equality and representation;
only construction from known coefficients and copying avoid reparsing.

The structured factory initializes the three storage fields used by the
installed Ax ``ParameterConstraint`` implementation. This bounded compatibility
surface is exercised against the upstream constructor in CPU contract tests.
No inequality, candidate generation or acquisition rule changes here.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from ax.core.parameter_constraint import ParameterConstraint


class NativeLinearConstraint(ParameterConstraint):
    """An Ax inequality with a structured, mathematically identical clone."""

    @classmethod
    def from_coefficients(cls, coefficients: Mapping[str, int | float], bound: int | float):
        parsed = {}
        for name, coefficient in coefficients.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f"Native constraint parameter names must be identifiers: {name!r}")
            value = float(coefficient)
            if not math.isfinite(value):
                raise ValueError("Native constraint coefficients must be finite")
            if value:
                parsed[name] = value
        limit = float(bound)
        if not math.isfinite(limit):
            raise ValueError("Native constraint bounds must be finite")
        if not parsed:
            raise ValueError("A native linear constraint must reference at least one parameter")
        result = cls.__new__(cls)
        result._constraint_dict = parsed
        result._bound = limit
        expression = " + ".join(f"{value!r}*{name}" for name, value in parsed.items())
        result._inequality_str = f"{expression} <= {limit!r}"
        return result

    @classmethod
    def from_constraint(cls, constraint: ParameterConstraint):
        return cls.from_coefficients(constraint.constraint_dict, constraint.bound)

    def clone(self):
        return type(self).from_coefficients(self.constraint_dict, self.bound)

    def clone_with_transformed_parameters(self, transformed_parameters):
        # Ax's base implementation leaves generic coefficients unchanged;
        # coordinate-changing transforms (e.g. UnitX) own that algebra.
        return self.clone()
