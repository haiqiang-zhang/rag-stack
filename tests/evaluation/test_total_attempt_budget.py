"""Total-attempt caps include initialization, penalties, and resumed IDs."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rag_stack.evaluation_budget import max_evaluations, remaining_evaluations


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "50"])
def test_attempt_limit_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="positive integer"):
        max_evaluations({"global": {"max_evaluations": value}})


def test_omitted_limit_preserves_success_budget():
    assert remaining_evaluations({"global": {"n_iterations": 50}}, 80) is None
    assert remaining_evaluations({"global": {"max_evaluations": 50}}, 49) == 1
    assert remaining_evaluations({"global": {"max_evaluations": 50}}, 60) == 0


def controller_fixture(*, cap=50, start=0, chunked=False):
    from rag_stack.controller import Controller

    controller = Controller.__new__(Controller)
    optimizer = SimpleNamespace(
        n_both_init=10,
        objective_names=["performance", "quality"],
        objective_costs={"performance": 1, "quality": 1},
        _pending_full_metrics=[],
        suggest=Mock(side_effect=lambda n_suggestions=1: (
            [{"x": index} for index in range(n_suggestions)], ["performance", "quality"],
        )),
        add_objectives=Mock(),
        get_pareto=Mock(return_value=([], [], [])),
    )
    if chunked:
        optimizer.init_chunks = [5, 5]
    controller.optimizer = optimizer
    controller.config = {"global": {"n_iterations": 50, "max_evaluations": cap}}
    controller._eval_counter = start
    controller._total_cost = 0
    controller._gt_count = 0
    controller._cm_count = 0
    controller._gt_memo_hits = 0
    controller._ensure_config = Mock()
    controller._minimal_metric_set = lambda: None
    controller._is_known_invalid = lambda config: True
    controller._save_eval_record = Mock()
    controller._update_summary = Mock()
    controller._failure_counts = {}
    controller._invalid_configs = []
    controller._assembly_results = []
    controller._checkpoint_loaded = True
    controller._measured_provider = None
    controller.project_dir = "/fixture"
    controller._ssops = SimpleNamespace(
        enumerate_all_configs=lambda: None,
        enrich_configs=lambda configs, base: configs,
    )
    controller._base_decoded_config = {}
    controller._build_obj_columns = lambda names: []
    controller._restore_persisted_perf_attribution = Mock()
    controller._save_pareto_frontier = Mock()
    return controller


@pytest.mark.parametrize("chunked", [False, True])
def test_initialization_is_truncated_to_remaining_attempts(chunked):
    controller = controller_fixture(cap=3, chunked=chunked)
    controller._run_phase_1(controller.optimizer, [])
    controller.optimizer.suggest.assert_called_once_with(n_suggestions=3)
    assert controller._eval_counter == 3
    assert controller._gt_count == 0  # duplicate/penalty attempts still spend the cap
    assert controller._save_eval_record.call_count == 3


def test_last_batch_cannot_overshoot_after_resume():
    controller = controller_fixture(start=49)
    result = controller._evaluate_objectives(
        [{"x": 1}, {"x": 2}, {"x": 3}], ["performance", "quality"], [],
    )
    assert controller._eval_counter == 50
    assert controller._save_eval_record.call_count == 1
    assert controller._save_eval_record.call_args.kwargs["eval_id"] == 49
    assert result[2] == 0


def test_completed_attempt_budget_does_not_request_more_initialization():
    controller = controller_fixture(start=50, chunked=True)
    controller._run_phase_1(controller.optimizer, [])
    controller.optimizer.suggest.assert_not_called()
    controller._save_eval_record.assert_not_called()


@pytest.mark.parametrize("start", [48, 50])
def test_completion_at_attempt_cap_retains_actual_valid_count(start):
    controller = controller_fixture(start=start)
    controller._gt_count = 7
    result = controller._get_pareto_impl()
    assert controller._eval_counter == 50
    assert result["gt_count"] == 7
    assert result["termination_reason"] == "max_evaluations"
    assert controller.optimizer.suggest.call_count == 50 - start
    assert controller._update_summary.call_args.kwargs["status"] == "completed"


def test_summary_reports_attempt_budget_separately(tmp_path):
    import json
    from rag_stack.controller import Controller

    controller = controller_fixture(start=50)
    controller.project_dir = str(tmp_path)
    controller._gt_count = 31
    Controller._update_summary(controller, status="completed")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["gt_count"] == 31
    assert summary["n_evaluations"] == summary["max_evaluations"] == 50
    assert summary["termination_reason"] == "max_evaluations"


def test_exhaustive_path_honors_cap_without_inventing_successes():
    controller = controller_fixture(cap=3)
    result = controller._evaluate_exhaustive([{"x": index} for index in range(7)])
    assert controller._eval_counter == 3
    assert controller._save_eval_record.call_count == 3
    assert result["gt_count"] == 0
    assert result["pareto_configs"] == []
