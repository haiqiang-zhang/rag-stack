"""Exact deployment inequalities without Ax, Torch, or performance models.

The caller supplies numeric parameter names and their finite domains. The
returned constraints use ``sum(coefficient * parameter) <= bound`` and can be
passed to Ax's native constrained search space. Nothing in this module proposes,
projects, ranks, or executes a configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class LinearConstraintSpec:
    """A plain, serializable linear inequality in original parameter units."""

    coefficients: dict[str, int]
    bound: int

    def satisfies(self, values: Mapping[str, int | float], *, tolerance: float = 1e-9) -> bool:
        return sum(coefficient * values[name] for name, coefficient in self.coefficients.items()) <= self.bound + tolerance


def _deduplicate(constraints: Sequence[LinearConstraintSpec]) -> tuple[LinearConstraintSpec, ...]:
    result = {}
    for constraint in constraints:
        coefficients = {name: value for name, value in sorted(constraint.coefficients.items()) if value}
        key = (tuple(coefficients.items()), constraint.bound)
        result.setdefault(key, LinearConstraintSpec(coefficients, constraint.bound))
    return tuple(result.values())


def _check_names(names: Sequence[str], description: str) -> None:
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{description} must contain nonempty parameter names")
    if len(names) != len(set(names)):
        raise ValueError(f"{description} must be unique")


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _partition_indices(size: int, cuts: Sequence[int]) -> list[list[int]]:
    groups = [[]]
    for index in range(size):
        groups[-1].append(index)
        if index < len(cuts) and cuts[index]:
            groups.append([])
    return groups


def _maximal_forbidden_cubes(patterns: Sequence[Sequence[int]], size: int) -> tuple[tuple[int, int], ...]:
    """Return all maximal Boolean cubes contained in the forbidden patterns.

    A cube is ``(value, mask)``: set mask bits are fixed to the corresponding
    value bit, and other positions are free. Quine--McCluskey merging combines
    cubes with the same mask that differ in exactly one fixed bit. Therefore
    every emitted cube contains forbidden assignments only. Keeping *all*
    prime cubes, rather than selecting a smaller Boolean cover, also retains
    their stronger continuous inequalities.
    """
    full_mask = (1 << size) - 1
    current = {(sum(bit << index for index, bit in enumerate(pattern)), full_mask)
               for pattern in patterns}
    primes = set()
    while current:
        merged = set()
        following = set()
        for value, mask in current:
            remaining = mask
            while remaining:
                bit = remaining & -remaining
                remaining ^= bit
                # Visit each neighboring pair only from its zero-bit side.
                if value & bit:
                    continue
                neighbor = (value | bit, mask)
                if neighbor in current:
                    merged.add((value, mask))
                    merged.add(neighbor)
                    following.add((value, mask ^ bit))
        primes.update(current - merged)
        current = following
    return tuple(sorted(primes, key=lambda cube: (cube[1].bit_count(), cube[1], cube[0])))


def _forbidden_cube_constraints(names: Sequence[str], patterns: Sequence[Sequence[int]]) -> tuple[LinearConstraintSpec, ...]:
    constraints = []
    for value, mask in _maximal_forbidden_cubes(patterns, len(names)):
        fixed = [(name, bool(value & (1 << index)))
                 for index, name in enumerate(names) if mask & (1 << index)]
        # Distance from the forbidden cube must be >= 1. Free bits do not
        # appear, so this dominates each of the cube's full-pattern no-goods.
        constraints.append(LinearConstraintSpec(
            {name: 1 if bit else -1 for name, bit in fixed},
            sum(bit for _, bit in fixed) - 1,
        ))
    return _deduplicate(constraints)


def compile_budget_constraints(
    width_names: Sequence[str | None],
    cut_names: Sequence[str],
    max_gpus: int,
    *,
    max_stage_gpus: int | None = None,
) -> tuple[LinearConstraintSpec, ...]:
    """Encode ``sum(group maxima) <= max_gpus`` exactly, without extra axes.

    ``width_names`` follows the complete ordered stage list; ``None`` marks a
    CPU-only slot. Widths must be in ``[0, max_stage_gpus]``; zero can represent
    an inactive stage. Cuts must be binary. Those domains are the caller's
    responsibility. A cut follows every slot except the last.

    For every ordered subset of GPU slots, choose one separating cut between
    each adjacent pair. If all selected cuts are set, the selected slots are
    in different groups and their widths must fit the budget. The implication
    depends only on those cuts, tightening the continuous relaxation compared
    with a guard on a complete cut pattern. Selecting each group's maximum
    proves that these inequalities enforce the complete footprint exactly.
    No minimum occupancy is imposed.
    """
    _positive_integer(max_gpus, "max_gpus")
    cap = max_gpus if max_stage_gpus is None else max_stage_gpus
    _positive_integer(cap, "max_stage_gpus")
    if not width_names or len(cut_names) != len(width_names) - 1:
        raise ValueError("One cut name is required between each pair of stage slots")
    _check_names(cut_names, "Cut names")
    widths = [name for name in width_names if name is not None]
    if any(not isinstance(name, str) or not name for name in widths):
        raise ValueError("Widths must be nonempty parameter names or None for CPU slots")
    if set(widths).intersection(cut_names):
        raise ValueError("Width and cut parameter names must be disjoint")

    constraints = []
    gpu_indices = [index for index, name in enumerate(width_names) if name is not None]
    for size in range(1, len(gpu_indices) + 1):
        relaxation = max(0, size * cap - max_gpus)
        if not relaxation:
            # The declared width bounds already imply every such inequality.
            continue
        for selected in combinations(gpu_indices, size):
            separating_cuts = [range(left, right) for left, right in zip(selected, selected[1:])]
            for boundaries in product(*separating_cuts):
                coefficients = {}
                for index in selected:
                    name = width_names[index]
                    coefficients[name] = coefficients.get(name, 0) + 1
                for boundary in boundaries:
                    coefficients[cut_names[boundary]] = relaxation
                constraints.append(LinearConstraintSpec(
                    coefficients, max_gpus + relaxation * len(boundaries),
                ))
    return _deduplicate(constraints)


def compile_structural_constraints(
    stages: Sequence[str],
    cut_names: Sequence[str],
    optional_stage_controls: Mapping[str, str] | None = None,
    *,
    placement_strategies: Callable[..., Sequence[Sequence[Sequence[str]]]] | None = None,
    placement_policies: Sequence[str] = ("collocated", "disaggregated"),
    min_num_gpus: int = 1,
    max_num_gpus: int = 4,
    max_num_gpus_per_stage: int = 4,
    allow_decode_collocation: bool = True,
) -> tuple[LinearConstraintSpec, ...]:
    """Compile exactly RAGO's allowed partitions for each optional-stage mask.

    The placement function returns groups in the input stage vocabulary.
    The default uses RAGO stage names. Multiple stages may share one binary
    activity control, for example an engine's two roles.
    Unlisted stages are always active. Cuts after inactive stages (and after the
    last active stage) have the canonical value zero. A boundary after an active
    stage survives when intervening inactive slots are removed.

    Unsupported activity/cut bit patterns are merged into maximal forbidden
    Boolean cubes and excluded by linear inequalities. This preserves the
    binary domain exactly while tightening its continuous relaxation. Actual
    GPU requests and their budget belong to separate constraints; this function
    does not guess memory or model feasibility.
    """
    if placement_strategies is None:
        from rago.deployment_geometry import placement_strategies

    _check_names(stages, "Stage names")
    _check_names(cut_names, "Cut names")
    if not stages or len(cut_names) != len(stages) - 1:
        raise ValueError("One cut name is required between each pair of stage slots")
    for name, value in (("min_num_gpus", min_num_gpus), ("max_num_gpus", max_num_gpus),
                        ("max_num_gpus_per_stage", max_num_gpus_per_stage)):
        _positive_integer(value, name)
    if min_num_gpus > max_num_gpus:
        raise ValueError("min_num_gpus cannot exceed max_num_gpus")
    controls = dict(optional_stage_controls or {})
    if set(controls).difference(stages):
        raise ValueError("Activity controls reference stages outside the ordered stage list")
    if any(not isinstance(name, str) or not name for name in controls.values()):
        raise ValueError("Activity controls must name nonempty binary parameters")
    control_names = sorted(set(controls.values()))
    _check_names(control_names, "Activity control names")
    if set(control_names).intersection(cut_names):
        raise ValueError("Activity control and cut parameter names must be disjoint")
    policies = (placement_policies,) if isinstance(placement_policies, str) else tuple(placement_policies)
    if not policies or set(policies).difference({"collocated", "disaggregated"}):
        raise ValueError("Placement policies must contain collocated and/or disaggregated")

    indices = {stage: index for index, stage in enumerate(stages)}
    forbidden = []
    for activity in product((0, 1), repeat=len(control_names)):
        enabled = dict(zip(control_names, activity))
        active_stages = [stage for stage in stages if stage not in controls or enabled[controls[stage]]]
        allowed = set()
        if active_stages:
            for policy in policies:
                for groups in placement_strategies(
                    active_stages, placement_policy=policy,
                    min_num_chips=min_num_gpus, max_num_chips=max_num_gpus,
                    max_num_chips_per_stage=max_num_gpus_per_stage,
                    allow_decode_collocation=allow_decode_collocation,
                ):
                    canonical = [0] * len(cut_names)
                    for group in groups[:-1]:
                        canonical[indices[group[-1]]] = 1
                    allowed.add(tuple(canonical))
        for cuts in product((0, 1), repeat=len(cut_names)):
            if cuts in allowed:
                continue
            forbidden.append((*activity, *cuts))
    return _forbidden_cube_constraints((*control_names, *cut_names), forbidden)


def compile_parallel_constraints(
    prefill_width: str,
    decode_width: str,
    prefill_pp: str,
    decode_pp: str,
    split_name: str,
    *,
    max_gpus: int = 4,
    enabled_name: str | None = None,
) -> tuple[LinearConstraintSpec, ...]:
    """Encode unified-engine equality and the NIXL PP=1 split restriction.

    Width and PP domains must contain only powers of two up to ``max_gpus``;
    optional widths and PP additionally contain zero. Consequently
    ``PP <= width`` also ensures integral ``TP = width / PP`` for active
    engines. Optional engines use width and PP zero when disabled.
    Model-specific TP/KV checks remain the caller's
    responsibility, as does the resource-group GPU budget.
    """
    _positive_integer(max_gpus, "max_gpus")
    names = [prefill_width, decode_width, prefill_pp, decode_pp, split_name]
    if enabled_name is not None:
        names.append(enabled_name)
    _check_names(names, "Parallelism parameter names")
    constraints = []
    for left, right in ((prefill_width, decode_width), (prefill_pp, decode_pp)):
        constraints.append(LinearConstraintSpec({left: 1, right: -1, split_name: -max_gpus}, 0))
        constraints.append(LinearConstraintSpec({right: 1, left: -1, split_name: -max_gpus}, 0))
    for width, pp in ((prefill_width, prefill_pp), (decode_width, decode_pp)):
        constraints.append(LinearConstraintSpec({pp: 1, split_name: max_gpus - 1}, max_gpus))
        if enabled_name is None:
            constraints.append(LinearConstraintSpec({pp: 1, width: -1}, 0))
        else:
            constraints.extend((
                LinearConstraintSpec({enabled_name: 1, width: -1}, 0),
                LinearConstraintSpec({width: 1, enabled_name: -max_gpus}, 0),
                LinearConstraintSpec({pp: 1, width: -1}, 0),
                LinearConstraintSpec({enabled_name: 1, pp: -1}, 0),
            ))
    if enabled_name is not None:
        constraints.append(LinearConstraintSpec({split_name: 1, enabled_name: -1}, 0))
    return _deduplicate(constraints)
