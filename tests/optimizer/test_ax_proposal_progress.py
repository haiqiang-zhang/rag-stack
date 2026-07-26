"""Durable Sobol progress is independent of accepted objective observations."""

from copy import deepcopy
import json

import pytest
from ax.adapter.torch import TorchAdapter
from ax.core.arm import Arm
from ax.core.parameter import ParameterType, RangeParameter
from ax.core.search_space import SearchSpace

from rag_stack.optimizer.botorch.ax_qnehvi import AxQNEHVI, _exact_ax_parameters
from rag_stack.optimizer.botorch.ax_qnehvi_mixedgp import AxQNEHVIMixedGP


@pytest.fixture(params=[AxQNEHVI, AxQNEHVIMixedGP])
def factory(request, monkeypatch):
    def no_fit(*args, **kwargs):
        pytest.fail("Proposal progress tests must not fit a BO model")
    monkeypatch.setattr(TorchAdapter, "_fit", no_fit)

    def make():
        return request.param(SearchSpace(parameters=[
            RangeParameter("x", ParameterType.FLOAT, lower=0.0, upper=1.0),
            RangeParameter("system__size", ParameterType.INT, lower=1, upper=128),
        ]), [{"objective_name": "quality", "ref_point": 0.0},
             {"objective_name": "performance", "ref_point": 0.0}],
            n_both_init=10, seed=44, use_gpu=False)
    return make


def saved_batch(factory):
    original = factory()
    configs, _ = original.suggest(10)
    requested = deepcopy(configs)
    history, records = [], []
    for index in range(6):
        canonical = deepcopy(configs[index])
        records.append({"native_eval_id": index,
                        "eval_type": "GT" if index < 5 else "INVALID",
                        "requested_config": requested[index],
                        "canonical_config": deepcopy(canonical)})
        if index < 5:
            history.append({"config": deepcopy(canonical), "eval_id": index,
                            "objectives": {"quality": 0.2 + index / 10, "performance": 10.0 + index}})
    state = json.loads(json.dumps(original.export_proposal_state()))
    return original, requested, state, history, records


def restore(factory, state, history, records):
    resumed = factory()
    resumed.warm_start(history)
    resumed.restore_proposal_state(state, committed_proposals=records)
    return resumed


def tell(optimizer, configs, first_id):
    optimizer.add_objectives(configs, {"quality": [0.7] * len(configs),
                                       "performance": [12.0] * len(configs)},
                             list(range(first_id, first_id + len(configs))))


def test_exact_pending_batch_and_raw_cursor_survive_failed_tail(factory):
    _, requested, state, history, records = saved_batch(factory)
    assert state["sobol_completed"] == 0  # The initial batch has not been told.
    assert state["sobol_generator_state"]["init_position"] >= 10
    resumed = restore(factory, state, history, records)
    assert resumed._eval_ids == list(range(5))
    assert len(resumed._client.experiment.lookup_data().df) == 10
    failed = _exact_ax_parameters(resumed, records[-1]["canonical_config"])
    assert Arm(parameters=failed).signature not in resumed._client.experiment.arms_by_signature_for_deduplication
    assert resumed._proposal_sobol_completed == 5
    assert len(resumed._restored_proposals) == 4
    for index in range(6, 10):
        configs, _ = resumed.suggest()
        assert configs == [requested[index]]
        assert resumed._proposal_sobol_state == state["sobol_generator_state"]
        tell(resumed, configs, index)
    strategy = resumed._client.generation_strategy
    assert not strategy._maybe_transition_to_next_node()
    extra, _ = resumed.suggest()
    trial = resumed._client.experiment.trials[resumed._pending_trial_indices[0]]
    assert trial.generator_run._generator_key == "Sobol"
    assert resumed._proposal_sobol_state["seed"] == state["sobol_generator_state"]["seed"]
    assert resumed._proposal_sobol_state["init_position"] > state["sobol_generator_state"]["init_position"]
    tell(resumed, extra, 10)
    assert resumed._proposal_sobol_completed == 10
    assert strategy._maybe_transition_to_next_node()
    assert "Sobol" not in strategy.current_node_name


def test_second_interruption_preserves_queued_arms_and_accepted_prefix(factory):
    _, requested, state, history, records = saved_batch(factory)
    resumed = restore(factory, state, history, records)
    configs, _ = resumed.suggest()
    canonical = deepcopy(configs[0])
    assert canonical == requested[6]
    second_state = json.loads(json.dumps(resumed.export_proposal_state()))
    assert len(second_state["pending"]) == 4
    assert second_state["sobol_completed"] == 5
    second_record = {"native_eval_id": 6, "eval_type": "GT",
                     "requested_config": requested[6], "canonical_config": canonical}
    history.append({"config": canonical, "eval_id": 6,
                    "objectives": {"quality": 0.7, "performance": 12.0}})
    again = restore(factory, second_state, history, [second_record])
    assert again._proposal_sobol_completed == 6
    pending, _ = again.suggest(3)
    assert pending == requested[7:10]
    assert again._proposal_sobol_state == state["sobol_generator_state"]


@pytest.mark.parametrize("corruption", [
    "seed", "raw_seed", "negative_seed", "space", "cursor", "cursor_before_batch",
    "missing_cursor", "request", "history", "missing_gt", "completed_count",
    "conditional_sampler", "projected_pending",
])
def test_mismatched_checkpoint_fails_before_replacing_warm_history(factory, corruption):
    _, _, state, history, records = saved_batch(factory)
    if corruption == "seed":
        state["seed"] += 1
    elif corruption == "raw_seed":
        state["sobol_generator_state"]["seed"] += 1
    elif corruption == "negative_seed":
        state["sobol_generator_state"]["seed"] = -1
    elif corruption == "space":
        state["space_fingerprint"] = "wrong"
    elif corruption == "cursor":
        state["sobol_generator_state"]["init_position"] = -1
    elif corruption == "cursor_before_batch":
        state["sobol_generator_state"]["init_position"] = 9
    elif corruption == "missing_cursor":
        state["sobol_generator_state"] = None
    elif corruption == "conditional_sampler":
        state["conditional_sampler"] = {}
    elif corruption == "projected_pending":
        state["pending"][0]["requested_parameters"]["x"] = 0.123456
    elif corruption == "request":
        records[0]["requested_config"]["x"] = 0.123456
    elif corruption == "history":
        history[0]["config"]["x"] = 0.123456
    elif corruption == "completed_count":
        state["sobol_completed"] = 5
    else:
        history.pop(0)
    resumed = factory()
    resumed.warm_start(history)
    original_client = resumed._client
    with pytest.raises(ValueError):
        resumed.restore_proposal_state(state, committed_proposals=records)
    assert resumed._client is original_client
    assert resumed._eval_ids == [item["eval_id"] for item in history]


def test_duplicate_outcome_consumes_a_draw_without_an_observation(factory):
    _, requested, state, history, records = saved_batch(factory)
    records[-1]["eval_type"] = "DUPLICATE"
    resumed = restore(factory, state, history, records)
    assert resumed._proposal_sobol_completed == 5
    assert resumed._eval_ids == list(range(5))
    pending, _ = resumed.suggest()
    assert pending == [requested[6]]


@pytest.mark.parametrize("outcome", ["GT", "CM", "GT_FP"])
def test_successful_committed_label_requires_accepted_observation(factory, outcome):
    _, _, state, history, records = saved_batch(factory)
    records[-1]["eval_type"] = outcome
    resumed = factory()
    resumed.warm_start(history)
    with pytest.raises(ValueError, match="successful proposal is absent"):
        resumed.restore_proposal_state(state, committed_proposals=records)


@pytest.mark.parametrize("outcome", ["OOM", "CONTEXT_OVERFLOW", "INVALID", "DUPLICATE", "CM", "GT_FP"])
def test_existing_penalty_observation_uses_accepted_history_not_outcome_label(factory, outcome):
    _, _, state, history, records = saved_batch(factory)
    records[-1]["eval_type"] = outcome
    history.append({"config": records[-1]["canonical_config"], "eval_id": 5,
                    "objectives": {"quality": 0.0, "performance": 0.0}})
    resumed = restore(factory, state, history, records)
    assert resumed._proposal_sobol_completed == 6
    assert resumed._eval_ids == list(range(6))
    assert resumed._obj_values[-1] == [0.0, 0.0]


def test_next_fresh_sobol_matches_uninterrupted_original_after_pending_batch(factory):
    original, _, state, history, records = saved_batch(factory)
    for index, trial_id in enumerate(original._pending_trial_indices):
        if index == 5:
            original._client.log_trial_failure(trial_id)
        else:
            original._client.complete_trial(trial_id, raw_data={"quality": 0.7, "performance": 12.0})
    expected_parameters, _ = original._client.get_next_trial()
    resumed = restore(factory, state, history, records)
    configs, _ = resumed.suggest(4)
    tell(resumed, configs, 6)
    extra, _ = resumed.suggest()
    assert _exact_ax_parameters(resumed, extra[0]) == expected_parameters


@pytest.mark.parametrize("legacy_history", [False, True])
def test_post_init_restore_retains_bo_pending_attribution_without_fitting(factory, legacy_history):
    # Reuse a valid full Sobol observation history, then an explicitly saved BO
    # proposal. This checks restoration only; no acquisition is generated.
    original = factory()
    configs, _ = original.suggest(10)
    tell(original, configs, 0)
    history = [{"config": cfg, "eval_id": index,
                "objectives": {"quality": 0.7, "performance": 12.0}}
               for index, cfg in enumerate(configs)]
    if legacy_history:
        original = factory()
        original.warm_start(history)
    state = original.export_proposal_state()
    if legacy_history:
        assert state["sobol_generator_state"] is None
    parameters = {"x": 0.123456, "system__size": 120}
    state["pending"] = [{"parameters": parameters,
                         "requested_parameters": parameters, "phase": "bo"}]
    resumed = restore(factory, state, history, [])
    assert len(resumed._client.generation_strategy._nodes) == 1
    proposed, _ = resumed.suggest()
    assert _exact_ax_parameters(resumed, proposed[0]) == parameters
    run = resumed._client.experiment.trials[resumed._pending_trial_indices[0]].generator_run
    assert "Sobol" not in run._generation_node_name
    assert run._generator_key == resumed._bo_generator.value
