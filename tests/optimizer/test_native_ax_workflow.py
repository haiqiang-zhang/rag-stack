"""Actual native Ax Sobol/BO generation against synthetic CPU objectives.

No evaluator, model weights, GPU services, or measured benchmark is started.
"""
from copy import deepcopy

import pytest
import torch

from tests.optimizer.test_native_semantic_space import config as semantic_config


@pytest.fixture(autouse=True)
def prohibit_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    def fail(*args, **kwargs):
        raise AssertionError("Native Ax integration tests must not initialize or probe CUDA")

    for method in ("is_available", "init", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, method, fail)
    monkeypatch.setattr(torch._C, "_cuda_init", fail)


def config(*, full):
    cfg = semantic_config(full=full, optional=False)
    pipeline = cfg["algo_search_space"]["pipeline"]
    pipeline.pop("rag_dataflow")
    nodes = pipeline["node_lines"][0]["nodes"]
    nodes[-1]["modules"][0]["model"] = "Qwen/Qwen2.5-7B-Instruct"
    # Three unordered choices ensure Ax really selects MixedSingleTaskGP;
    # Ax treats binary choices as ordered even with is_ordered=False.
    nodes.insert(-1, {"stage": "prompt_maker", "modules": [
        {"component": component, "prompt": "Question: {query}"}
        for component in ("fstring", "long_context_reorder", "window_replacement")
    ]})
    return cfg


def optimizer(*, full, n_init=3):
    from rag_stack.optimizer.botorch.ax_qnehvi_mixedgp import AxQNEHVIMixedGP
    from rag_stack.search_space.rag_search_space import RagSearchSpace
    adapter = RagSearchSpace.from_yaml(config(full=full))
    return AxQNEHVIMixedGP(
        adapter.ss,
        [{"objective_name": "quality", "ref_point": 0.0},
         {"objective_name": "performance", "ref_point": 0.0}],
        ssops=adapter, use_gpu=False, seed=43, n_both_init=n_init,
        num_restarts=2, raw_samples=16,
    )


def observe(owner, configs, index):
    values = {"quality": 0.25 + 0.07 * index, "performance": 10.0 - index}
    owner.add_objectives(configs, {key: [value] for key, value in values.items()}, eval_ids=[index])
    return {"config": deepcopy(configs[0]), "objectives": values, "eval_id": index}


def assert_exact_runtime(owner, proposed, *, full):
    from rag_stack.search_space.native_deployment_layout import resolve_native_deployment
    adapter = owner._ssops
    trial = owner._client.experiment.trials[owner._pending_trial_indices[0]]
    arm = deepcopy(trial.arm.parameters)
    adapter.ss.validate_membership(arm)
    assert proposed == adapter.decode_to_nested(arm)
    runtime, lines = adapter.resolve_pipeline_block(adapter._config, proposed)
    if full:
        dims, contract = resolve_native_deployment(
            adapter._config, {"pipeline": runtime, "node_lines": lines}, proposed["system"],
        )
        for key, value in proposed["system"].items():
            if key.startswith(("num_gpus_", "pipeline_parallel_", "cut_after_")):
                assert contract["coordinates"][key] == value
        layout = dims["candidate_system_layout"]
        for stage, record in layout["performance_stages"].items():
            if record["kind"] == "gpu":
                assert record["num_chips"] == proposed["system"]["num_gpus_" + stage]
    assert trial.arm.parameters == arm
    assert trial.status.is_running
    return trial, arm


@pytest.mark.parametrize("full", [False, True], ids=["curated", "full"])
def test_native_ax_sobol_and_real_mixed_gp_qlognehvi_keep_exact_arms(monkeypatch, full):
    from ax.service.ax_client import AxClient
    from botorch.models.gp_regression_mixed import MixedSingleTaskGP
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement

    actual_get_next_trial = AxClient.get_next_trial
    calls = []

    def tracked_get_next_trial(client, *args, **kwargs):
        calls.append(client)
        return actual_get_next_trial(client, *args, **kwargs)

    monkeypatch.setattr(AxClient, "get_next_trial", tracked_get_next_trial)
    owner = optimizer(full=full)
    for index in range(4):
        proposed, _ = owner.suggest()
        trial, arm = assert_exact_runtime(owner, proposed[0], full=full)
        assert trial.generator_run._generator_key == (owner._sobol_generator.value if index < 3 else owner._bo_generator.value)
        observe(owner, proposed, index)
        assert trial.arm.parameters == arm and trial.status.is_completed
    assert len(calls) == 4
    assert not any(trial.status.is_abandoned for trial in owner._client.experiment.trials.values())
    generator = owner._client.generation_strategy.adapter.generator
    assert generator.botorch_acqf_class is qLogNoisyExpectedHypervolumeImprovement
    model = generator.surrogate.model
    models = list(model.models) if hasattr(model, "models") else [model]
    assert models and all(isinstance(item, MixedSingleTaskGP) for item in models)


@pytest.mark.parametrize("full", [False, True], ids=["curated", "full"])
def test_native_ax_resume_keeps_pending_arm_and_sobol_cursor(full):
    original = optimizer(full=full, n_init=4)
    first, _ = original.suggest()
    history = [observe(original, first, 0)]
    pending, _ = original.suggest()
    state = original.export_proposal_state()
    trial = original._client.experiment.trials[original._pending_trial_indices[0]]
    assert state["pending"][0]["parameters"] == trial.arm.parameters
    resumed = optimizer(full=full, n_init=4)
    resumed.warm_start(history)
    resumed.restore_proposal_state(state, committed_proposals=[])
    restored, _ = resumed.suggest()
    assert restored == pending
    assert_exact_runtime(resumed, restored[0], full=full)
    observe(original, pending, 1)
    observe(resumed, restored, 1)
    expected, _ = original.suggest()
    actual, _ = resumed.suggest()
    assert actual == expected
    assert resumed.export_proposal_state()["sobol_generator_state"] == original.export_proposal_state()["sobol_generator_state"]


def test_actual_full_space_polytope_fallback_remains_unique_and_resumable(monkeypatch):
    from pathlib import Path
    import yaml
    from rag_stack.optimizer.botorch.ax_qnehvi_mixedgp import AxQNEHVIMixedGP
    from rag_stack.optimizer.botorch import native_sobol
    from rag_stack.search_space.rag_search_space import RagSearchSpace

    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] /
                         "configs/paper/dragonball_fully_symmetric.yaml").read_text())
    adapter = RagSearchSpace.from_yaml(cfg)
    fallback_calls = []
    actual_sampler = native_sobol.HitAndRunPolytopeSampler

    def checked_sampler(*args, **kwargs):
        assert kwargs["interior_point"] is None
        fallback_calls.append(kwargs["seed"])
        return actual_sampler(*args, **kwargs)

    monkeypatch.setattr(native_sobol, "HitAndRunPolytopeSampler", checked_sampler)

    def create():
        return AxQNEHVIMixedGP(
            adapter.ss, [{"objective_name": "quality", "ref_point": 0.0},
                         {"objective_name": "performance", "ref_point": 0.0}],
            ssops=adapter, use_gpu=False, seed=43, n_both_init=4,
            num_restarts=2, raw_samples=16,
        )

    original = create()
    first, _ = original.suggest()
    assert_exact_runtime(original, first[0], full=True)
    history = [observe(original, first, 0)]
    pending, _ = original.suggest()
    assert pending != first
    assert_exact_runtime(original, pending[0], full=True)
    state = original.export_proposal_state()
    resumed = create()
    resumed.warm_start(history)
    resumed.restore_proposal_state(state, committed_proposals=[])
    restored, _ = resumed.suggest()
    assert restored == pending
    observe(original, pending, 1)
    observe(resumed, restored, 1)
    expected, _ = original.suggest()
    actual, _ = resumed.suggest()
    assert actual == expected and actual not in (first, pending)
    assert_exact_runtime(resumed, actual[0], full=True)
    assert resumed.export_proposal_state()["sobol_generator_state"] == original.export_proposal_state()["sobol_generator_state"]
    sobol_seed = state["sobol_generator_state"]["seed"]
    assert fallback_calls == [sobol_seed, sobol_seed + 1, sobol_seed + 2, sobol_seed + 2]


def test_native_sobol_preserves_stock_unconstrained_sequence_and_registration():
    import numpy as np
    from ax.adapter.registry import Generators
    from ax.core.search_space import SearchSpaceDigest
    from ax.generators.random.sobol import SobolGenerator
    from rag_stack.optimizer.botorch.native_sobol import NativeGenerators, NativeSobolGenerator

    assert Generators.SOBOL.generator_class is SobolGenerator
    assert NativeGenerators.SOBOL.generator_class is NativeSobolGenerator
    digest = SearchSpaceDigest(feature_names=["x", "y"], bounds=[(0, 1), (0, 1)])
    stock, native = SobolGenerator(seed=43), NativeSobolGenerator(seed=43)
    for _ in range(2):
        expected = stock.gen(3, search_space_digest=digest, rounding_func=lambda x: x)
        actual = native.gen(3, search_space_digest=digest, rounding_func=lambda x: x)
        assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
        assert stock._get_state() == native._get_state()


@pytest.mark.parametrize("full", [False, True], ids=["curated", "full"])
def test_native_discrete_initialization_retry_budget_is_forwarded_equally(full):
    from rag_stack.optimizer.botorch.ax_qnehvi_mixedgp import AxQNEHVIMixedGP
    from rag_stack.search_space.rag_search_space import RagSearchSpace

    adapter = RagSearchSpace.from_yaml(config(full=full))
    owner = AxQNEHVIMixedGP(
        adapter.ss, [{"objective_name": "quality", "ref_point": 0.0},
                     {"objective_name": "performance", "ref_point": 0.0}],
        ssops=adapter, use_gpu=False, seed=43, n_both_init=2,
        num_restarts=20, raw_samples=1024, max_tries=65536,
    )
    options = owner._generator_gen_kwargs["model_gen_options"]["optimizer_kwargs"]
    assert options == {"num_restarts": 20, "raw_samples": 1024, "max_tries": 65536}


def test_native_standard_ax_qnehvi_fails_closed_before_generation():
    from rag_stack.optimizer.botorch.ax_qnehvi import AxQNEHVI
    from rag_stack.search_space.rag_search_space import RagSearchSpace
    adapter = RagSearchSpace.from_yaml(config(full=True))
    with pytest.raises(ValueError, match="requires ax_qnehvi_mixedgp"):
        AxQNEHVI(adapter.ss, [{"objective_name": "quality", "ref_point": 0.0},
                              {"objective_name": "performance", "ref_point": 0.0}],
                  ssops=adapter, use_gpu=False, n_both_init=2)


def test_structured_constraint_matches_ax_string_constructor_without_symbolic_clones(monkeypatch):
    from ax.core.parameter_constraint import ParameterConstraint
    from rag_stack.search_space.ax_linear_constraint import NativeLinearConstraint

    upstream = ParameterConstraint("2*x + -3*y <= 5")
    native = NativeLinearConstraint.from_coefficients({"x": 2, "y": -3}, 5)
    assert native.constraint_dict == upstream.constraint_dict
    assert native.bound == upstream.bound and repr(native) == repr(upstream)
    for x in (0, 1, 2, 4):
        for y in (0, 1, 2, 4):
            assert native.check({"x": x, "y": y}) == upstream.check({"x": x, "y": y})

    def reparsing_forbidden(*args, **kwargs):
        pytest.fail("Structured constraint copies must not invoke SymPy parsing")

    monkeypatch.setattr(ParameterConstraint, "__init__", reparsing_forbidden)
    for copied in (native.clone(), native.clone_with_transformed_parameters({}),
                   NativeLinearConstraint.from_constraint(native)):
        assert copied == native and copied is not native
        assert copied.constraint_dict is not native.constraint_dict
    native.bound = 7
    assert native.clone().bound == 7


@pytest.mark.parametrize("coefficients,bound", [({"x": float("nan")}, 1), ({"x": 1}, float("inf")),
                                               ({"x": 0}, 1), ({"invalid-name": 1}, 1)])
def test_structured_constraint_rejects_invalid_numeric_contract(coefficients, bound):
    from rag_stack.search_space.ax_linear_constraint import NativeLinearConstraint
    with pytest.raises(ValueError):
        NativeLinearConstraint.from_coefficients(coefficients, bound)


@pytest.mark.parametrize("dataset,algorithm", [("dragonball", 30), ("msmarco", 26)])
def test_actual_paired_paper_spaces_preserve_algorithm_features_and_knob_counts(dataset, algorithm):
    from pathlib import Path
    import yaml
    from rag_stack.search_space.rag_search_space import RagSearchSpace

    root = Path(__file__).resolve().parents[2]
    paper = yaml.safe_load((root / "configs/paper/dragonball_fully_symmetric.yaml").read_text())
    baseline_path = root / "configs/baselines" / f"sgs_h100x4_{dataset}_mixedgp_measured_s43.yaml"
    expert = yaml.safe_load(baseline_path.read_text())
    spaces = []
    for arm, system_count in (("curated", 2), ("full", 21)):
        cfg = deepcopy(paper)
        cfg["algo_search_space"] = expert["algo_search_space"]
        if arm == "curated":
            system_space = deepcopy(expert["system"]["system_design_space"])
            system_space["dynamic_batch_timeout_s"] = 0.002
            cfg["system"]["system_design_space"] = system_space
            cfg["system"]["deployment_presets"] = expert["system"]["deployment_presets"]
        space = RagSearchSpace.from_yaml(cfg).ss
        assert len(space.parameters) == algorithm + system_count
        assert sum(name.startswith("system__") for name in space.parameters) == system_count
        timeout = "system__dynamic_batch_timeout_s"
        if arm == "full":
            assert space.parameters[timeout].values == [0.002, 0.01, 0.05]
            requests = space.parameters["system__batch_size_request"].values
            decodes = space.parameters["system__batch_size_decode"].values
            expert_pairs = [tuple(map(int, preset.split("x"))) for preset in
                            expert["system"]["system_design_space"]["batch_preset"]]
            assert max(requests) == max(request for request, _ in expert_pairs) == 128
            assert max(decodes) == max(decode for _, decode in expert_pairs) == 256
            assert all(request in requests and decode in decodes and request <= decode
                       for request, decode in expert_pairs)
        else:
            assert timeout not in space.parameters
        assert space.parameter_constraints
        spaces.append(space)
    algorithm_parameters = lambda space: [str(parameter) for name, parameter in space.parameters.items()
                                         if not name.startswith("system__")]
    assert algorithm_parameters(spaces[0]) == algorithm_parameters(spaces[1])
    assert len(spaces[1].parameter_constraints) > len(spaces[0].parameter_constraints)


def test_cpu_device_resolution_never_probes_cuda():
    from rag_stack.optimizer.utils import default_tkwargs
    assert default_tkwargs(prefer_gpu=False)["device"].type == "cpu"
    assert default_tkwargs({"device": "cpu"})["device"].type == "cpu"
