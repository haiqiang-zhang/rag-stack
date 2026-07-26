"""Optional total-attempt limits, separate from the successful-GT budget."""

from __future__ import annotations


def max_evaluations(config: dict) -> int | None:
    """Read an explicit cap; ``None`` preserves historical success counting."""
    value = (config.get("global") or {}).get("max_evaluations")
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError("[global.max_evaluations] Must be a positive integer or null.")
    return value


def remaining_evaluations(config: dict, next_eval_id: int) -> int | None:
    """Remaining attempt slots, including initialization and restored attempts.

    The controller's monotone evaluation-ID high watermark includes successful,
    infeasible, duplicate and failed evaluations. Retries of the same candidate
    share one evaluation ID and therefore consume one slot.
    """
    limit = max_evaluations(config)
    return None if limit is None else max(0, limit - next_eval_id)
