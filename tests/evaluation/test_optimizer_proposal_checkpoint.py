"""Durable proposal progress is independent of accepted objective history."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ax.core.parameter import ParameterType, RangeParameter
from ax.core.search_space import SearchSpace

from rag_stack.controller import (
    Controller, _PROPOSAL_CHECKPOINT_FILENAME, _PROPOSAL_RESUME_FILENAME,
)
from rag_stack.evaluation_budget import remaining_evaluations
from rag_stack.optimizer.botorch.ax_qnehvi import AxQNEHVI
from rag_stack.types import EvalType


def controller(tmp_path, *, seed=44):
    owner = Controller.__new__(Controller)
    space = SearchSpace(parameters=[
        RangeParameter("generator__temperature", ParameterType.FLOAT, lower=0.0, upper=1.0),
    ])
    owner.optimizer = AxQNEHVI(space, [
        {"objective_name": "quality", "ref_point": 0.0},
        {"objective_name": "performance", "ref_point": 0.0},
    ], seed=seed, n_both_init=10, use_gpu=False)
    owner.search_space = space
    owner.config = {"optimizer": {"type": "ax_qnehvi"},
                    "global": {"max_evaluations": 50, "n_iterations": 50}}
    owner.project_dir = str(tmp_path)
    owner._project_config_raw = json.dumps(owner.config, sort_keys=True)
    owner._base_decoded_config = {}
    owner._ssops = SimpleNamespace(
        enrich_configs=lambda configs, base: deepcopy(configs),
        decode_to_nested=owner.optimizer._ssops.decode_to_nested,
        hierarchical_selector_paths=lambda: set(),
    )
    owner._eval_counter = 0
    owner._gt_count = owner._cm_count = 0
    owner._failure_counts = {}
    owner._invalid_configs = []
    owner._invalid_config_keys = set()
    owner._combined_quality_spec = None
    owner._measured_provider = None
    owner._quality_memo_enabled = False
    owner._quality_memo = {}
    owner._checkpoint_loaded = False
    owner._pending_optimizer_observation_metadata = lambda: None
    return owner


def commit(owner, config, eval_id, outcome=EvalType.GT, *, capture=True):
    owner._eval_counter = eval_id + 1
    if capture:
        owner._checkpoint_proposal_config(eval_id, config)
    valid = outcome == EvalType.GT
    objectives = {"performance": 10.0 + eval_id, "quality": 0.5} if valid else {}
    directory = Path(owner.project_dir) / "evaluations" / f"eval_{eval_id:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    if valid:
        (directory / "performance.json").write_text(json.dumps({"performance_score": 10.0 + eval_id}))
    owner._save_eval_record(
        eval_id=eval_id, config=config, pipeline_config=config,
        eval_type=outcome, objectives=objectives,
        quality_metrics={"answer_correctness": 0.5} if valid else None,
        assembly_result=None, obj_columns=["performance", "quality"],
        eval_error="measurement rejected" if not valid else "",
    )


def initial_batch(owner):
    configs, _ = owner.optimizer.suggest(10)
    original = deepcopy(configs)
    owner._checkpoint_proposal_batch(configs)
    return configs, original


def test_import_restores_five_gt_and_four_pending_without_replaying_invalid(tmp_path):
    original = controller(tmp_path)
    configs, requested = initial_batch(original)
    for eval_id in range(6):
        commit(original, configs[eval_id], eval_id, EvalType.GT if eval_id < 5 else EvalType.INVALID)
    checkpoint = tmp_path / _PROPOSAL_CHECKPOINT_FILENAME
    imported = tmp_path / _PROPOSAL_RESUME_FILENAME
    checkpoint.rename(imported)
    import_bytes = imported.read_bytes()

    resumed = controller(tmp_path)
    resumed._load_checkpoint()
    assert resumed._eval_counter == 6
    assert resumed._gt_count == 5
    assert remaining_evaluations(resumed.config, resumed._eval_counter) == 44
    assert resumed.optimizer._eval_ids == [0, 1, 2, 3, 4]
    assert resumed.optimizer._configs[0] == requested[0]
    assert resumed.optimizer.export_proposal_state()["sobol_completed"] == 5
    assert len(resumed.optimizer._restored_proposals) == 4
    assert resumed._invalid_configs == []

    following, _ = resumed.optimizer.suggest()
    assert following == [requested[6]]
    resumed._checkpoint_proposal_batch(following)
    commit(resumed, following[0], 6)
    # A second interruption before batch feedback must preserve both progress
    # and the still-queued original proposals, using the durable file first.
    again = controller(tmp_path)
    again._load_checkpoint()
    assert again._eval_counter == 7
    assert again._gt_count == 6
    assert again.optimizer._eval_ids == [0, 1, 2, 3, 4, 6]
    following, _ = again.optimizer.suggest(3)
    assert following == requested[7:10]
    assert imported.read_bytes() == import_bytes
    assert checkpoint.exists()


def test_pending_only_checkpoint_is_restored_before_first_evaluation(tmp_path):
    original = controller(tmp_path)
    _, requested = initial_batch(original)
    resumed = controller(tmp_path)
    resumed._load_checkpoint()
    assert resumed._checkpoint_loaded
    assert resumed._eval_counter == 0
    assert resumed.optimizer._eval_ids == []
    assert resumed.optimizer.suggest(10)[0] == requested


def test_failure_only_checkpoint_advances_without_fabricating_observations(tmp_path):
    original = controller(tmp_path)
    configs, requested = initial_batch(original)
    commit(original, configs[0], 0, EvalType.INVALID)
    resumed = controller(tmp_path)
    resumed._load_checkpoint()
    assert resumed._eval_counter == 1
    assert resumed._gt_count == 0
    assert resumed.optimizer._eval_ids == []
    assert resumed.optimizer.suggest()[0] == [requested[1]]


@pytest.mark.parametrize("mismatch", ["seed", "space", "checksum", "ledger"])
def test_resume_mismatches_fail_before_warm_start(tmp_path, mismatch):
    original = controller(tmp_path)
    configs, _ = initial_batch(original)
    commit(original, configs[0], 0)
    resumed = controller(tmp_path, seed=45 if mismatch == "seed" else 44)
    resumed.optimizer.warm_start = Mock(side_effect=AssertionError("must validate before mutation"))
    if mismatch == "space":
        resumed.search_space = SearchSpace(parameters=[
            RangeParameter("generator__temperature", ParameterType.FLOAT, lower=0.0, upper=2.0),
        ])
    elif mismatch == "checksum":
        path = tmp_path / _PROPOSAL_CHECKPOINT_FILENAME
        data = json.loads(path.read_text())
        data["optimizer_state"]["seed"] = 123
        path.write_text(json.dumps(data))
    elif mismatch == "ledger":
        path = tmp_path / "all_evaluations.csv"
        path.write_text(path.read_text().replace("10.000000", "99.000000"))
    with pytest.raises(ValueError, match="mismatch"):
        resumed._load_checkpoint()
    resumed.optimizer.warm_start.assert_not_called()


def test_csv_commit_before_checkpoint_replace_is_reconciled_exactly(tmp_path, monkeypatch):
    original = controller(tmp_path)
    configs, requested = initial_batch(original)
    original._eval_counter = 1
    original._checkpoint_proposal_config(0, configs[0])
    before_commit = (tmp_path / _PROPOSAL_CHECKPOINT_FILENAME).read_bytes()
    # The ledger append succeeds, then the atomic checkpoint write fails.
    monkeypatch.setattr(original, "_persist_proposal_checkpoint", Mock(side_effect=OSError("disk failure")))
    with pytest.raises(RuntimeError, match="Failed to persist"):
        commit(original, configs[0], 0, capture=False)
    assert (tmp_path / _PROPOSAL_CHECKPOINT_FILENAME).read_bytes() == before_commit
    resumed = controller(tmp_path)
    resumed._load_checkpoint()
    assert resumed._eval_counter == 1
    assert resumed._gt_count == 1
    assert resumed.optimizer._eval_ids == [0]
    assert resumed.optimizer.suggest()[0] == [requested[1]]


def test_unknown_uncommitted_native_directory_fails_closed(tmp_path):
    original = controller(tmp_path)
    initial_batch(original)
    (tmp_path / "evaluations" / "eval_0000").mkdir(parents=True)
    resumed = controller(tmp_path)
    with pytest.raises(ValueError, match="uncommitted native attempt"):
        resumed._load_checkpoint()


def test_checkpoint_failure_prevents_initial_evaluation(tmp_path, monkeypatch):
    original = controller(tmp_path)
    original._evaluate_objectives = Mock(side_effect=AssertionError("evaluation must not begin"))
    monkeypatch.setattr("rag_stack.controller.os.replace", Mock(side_effect=OSError("disk failure")))
    with pytest.raises(OSError, match="disk failure"):
        original._run_phase_1(original.optimizer, [])
    original._evaluate_objectives.assert_not_called()
    assert not list(tmp_path.glob(".optimizer_proposals-*"))


def test_semantic_csv_columns_survive_json_key_reordering(tmp_path):
    owner = controller(tmp_path)
    config = {"pipeline": {"sequential": {"z": 2, "a": 1}}}
    reordered = json.loads(json.dumps(config, sort_keys=True))
    assert owner._proposal_config_columns(config) == owner._proposal_config_columns(reordered)
