"""qNEHVI baseline via Ax's ``AxClient``.

Uses Ax's Service API (``AxClient``), which defaults to ``BOTORCH_MODULAR`` with
``qNoisyExpectedHypervolumeImprovement`` (qNEHVI) — the current Ax/BoTorch
recommended acquisition function for multi-objective BO. This class exists to
benchmark **qNEHVI specifically** against the other algorithms in the registry
(ParEGO, EHVI, ParEGO+metrics, …); the "Ax" prefix in the class name just
records which implementation we call — the comparison is algorithm-vs-algorithm.

Non-decoupled: every ``suggest()`` returns all objective names → 1 GT call per
iter, ``cm=0``.

Hierarchical search spaces are supported end-to-end:
- ``ChoiceParameter.dependents`` on the input ``SearchSpace`` is forwarded to
  AxClient via the ``dependents`` field on each choice parameter dict.
- AxClient's ``get_next_trial()`` only returns active parameters for the chosen
  branch; inactive params are omitted, so the ``__`` segment parsing below
  naturally yields the same hierarchical-dict shape produced by
  ``cs_config_to_dict`` in the SMAC optimizers.
"""

from copy import copy, deepcopy
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from ax.adapter.registry import Generators
from ax.core.arm import Arm
from ax.core.generator_run import GeneratorRun
from ax.core.parameter import ChoiceParameter, ParameterType, RangeParameter
from ax.core.search_space import SearchSpace
from ax.generation_strategy.dispatch_utils import calculate_num_initialization_trials
from ax.generation_strategy.generation_node import GenerationStep
from ax.generation_strategy.generation_strategy import GenerationStrategy
from ax.service.ax_client import AxClient, ObjectiveProperties
from botorch.acquisition.multi_objective.logei import (
    qLogNoisyExpectedHypervolumeImprovement,
)

from rag_stack.search_space.ax_search_space_ops import AxSearchSpaceOps
from ..base import BaseOptimizer
from ..utils import default_tkwargs

logger = logging.getLogger("RAG-Stack")


def _search_space_to_ax_parameters(search_space: SearchSpace) -> List[Dict[str, Any]]:
    """Convert an Ax ``SearchSpace`` into AxClient's parameter-dict format."""
    params: List[Dict[str, Any]] = []
    for name, p in search_space.parameters.items():
        if isinstance(p, RangeParameter):
            entry: Dict[str, Any] = {
                "name": name,
                "type": "range",
                "bounds": [p.lower, p.upper],
                "value_type": "float" if p.parameter_type == ParameterType.FLOAT else "int",
            }
            if getattr(p, "log_scale", False):
                entry["log_scale"] = True
            params.append(entry)
        elif isinstance(p, ChoiceParameter):
            entry = {
                "name": name,
                "type": "choice",
                "values": list(p.values),
                "is_ordered": bool(getattr(p, "is_ordered", False)),
                "sort_values": bool(getattr(p, "sort_values", False)),
            }
            # ChoiceParameter.dependents raises NotImplementedError for
            # non-hierarchical params in Ax ≥ 1.x. is_hierarchical is the
            # correct gate before accessing dependents.
            try:
                if getattr(p, "is_hierarchical", False):
                    deps = p.dependents
                    if deps:
                        entry["dependents"] = dict(deps)
            except (NotImplementedError, AttributeError):
                pass
            params.append(entry)
        else:
            logger.warning(
                f"AxQNEHVI: unsupported parameter type {type(p).__name__} "
                f"for '{name}' — skipping"
            )
    return params


def _pareto_mask(Y: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows (maximization)."""
    n = len(Y)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominated = np.all(Y[i] >= Y, axis=1) & np.any(Y[i] > Y, axis=1)
        dominated[i] = False
        is_pareto[dominated] = False
    return is_pareto


def _scalar_objective_value(value: Any) -> float:
    """Return the scalar value Ax optimizes for a controller objective payload."""
    if isinstance(value, dict):
        if "combined" not in value:
            raise ValueError(f"composite objective is missing 'combined': {value}")
        value = value["combined"]
    return float(value)


def _active_ax_parameters(ssops: AxSearchSpaceOps, config: dict) -> Dict[str, Any]:
    """Convert a nested controller config into Ax's flat active parameters."""
    params = ssops.active_flat_config(config, require_all_active=True)
    # Ax parameterization accepts plain JSON-ish Python scalar types. Values
    # produced by decode_flat are normally already plain, but this makes the
    # warm-start path robust to numpy scalar values read back from CSV.
    return {
        k: (v.item() if hasattr(v, "item") else v)
        for k, v in params.items()
    }


def _exact_ax_parameters(optimizer, config: dict) -> Dict[str, Any]:
    """Select active coordinates without rounding/clamping supplied values."""
    exact = {}
    for name, value in _active_ax_parameters(optimizer._ssops, config).items():
        decoded = optimizer._ssops.decode_to_nested({name: value})
        supplied = config
        while isinstance(decoded, dict):
            if len(decoded) != 1:
                raise ValueError(f"Cannot map active Ax coordinate {name}")
            key, decoded = next(iter(decoded.items()))
            if not isinstance(supplied, dict) or key not in supplied:
                raise ValueError(f"Config is missing active coordinate {name}")
            supplied = supplied[key]
        exact[name] = supplied.item() if hasattr(supplied, "item") else supplied
    optimizer._client.experiment.search_space.validate_membership(exact)
    return exact


def _proposal_space_fingerprint(optimizer) -> str:
    payload = {"parameters": _search_space_to_ax_parameters(optimizer.search_space),
               "objectives": optimizer.objectives}
    if optimizer.search_space.parameter_constraints:
        payload["parameter_constraints"] = _ax_parameter_constraints(optimizer.search_space)
    native_metadata = getattr(optimizer.search_space, "_rag_native_metadata", None)
    if native_metadata is not None:
        payload["native_semantic_encoding"] = native_metadata
        payload["native_initialization_policy"] = "ax_sobol_fresh_polytope_interior_v1"
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _expected_sobol_seed(seed: int) -> int:
    # Ax RandomGenerator's default seed is its first torch.randint under
    # AxClient's seeded context. A private CPU generator avoids touching the
    # process RNG or any device while checking persisted state.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return int(torch.randint(high=100_000, size=(1,), generator=generator).item())


def _initialize_proposal_progress(optimizer) -> None:
    optimizer._proposal_sobol_completed = 0
    optimizer._proposal_sobol_state = None
    optimizer._restored_proposals = []
    config = getattr(optimizer._ssops, "_config", None)
    if config is None and hasattr(optimizer.search_space, "_rag_native_config"):
        from rag_stack.search_space.rag_search_space import RagSearchSpace
        config = optimizer.search_space._rag_native_config
        optimizer._ssops = RagSearchSpace(optimizer.search_space)
        optimizer._ssops._config = config


def _is_sobol_run(run) -> bool:
    return run._generator_key in {"Sobol", "RAGStackSobol"}


def _suggest_ax_proposals(optimizer, n_suggestions: int):
    n = max(1, int(n_suggestions))
    configs, indices = [], []
    # Restored proposals were already drawn. Drain them before drawing again;
    # their cursor is the post-batch cursor, not the attempted-prefix length.
    for _ in range(n):
        if optimizer._restored_proposals:
            config, trial_idx = optimizer._restored_proposals.pop(0)
        else:
            params, trial_idx = optimizer._client.get_next_trial()
            if optimizer.search_space.parameter_constraints:
                optimizer.search_space.validate_membership(params)
            config = optimizer._ssops.decode_to_nested(params)
            run = optimizer._client.experiment.trials[trial_idx].generator_run
            if _is_sobol_run(run):
                state = run._generator_state_after_gen
                if not isinstance(state, dict) or not {"seed", "init_position"} <= state.keys():
                    raise RuntimeError("Ax Sobol proposal is missing restorable generator state")
                optimizer._proposal_sobol_state = deepcopy(state)
        configs.append(config)
        indices.append(trial_idx)
    optimizer._pending_trial_indices = indices
    optimizer._pending_configs = configs
    return configs, list(optimizer.objective_names)


def _export_ax_proposal_state(optimizer) -> Dict[str, Any]:
    pending = []
    pairs = list(zip(optimizer._pending_configs, optimizer._pending_trial_indices))
    pairs.extend(optimizer._restored_proposals)
    for config, trial_idx in pairs:
        trial = optimizer._client.experiment.trials[trial_idx]
        if not trial.status.is_running or trial.arm is None or trial.generator_run is None:
            raise ValueError("Only running proposals can be checkpointed as pending")
        run = trial.generator_run
        parameters = deepcopy(trial.arm.parameters)
        if _exact_ax_parameters(optimizer, config) != parameters:
            raise ValueError("Pending config differs from its Ax arm")
        pending.append({
            "parameters": parameters,
            "requested_parameters": deepcopy(parameters),
            "phase": "sobol" if _is_sobol_run(run) else "bo",
        })
    return {
        "schema_version": 1,
        "optimizer_class": type(optimizer).__name__,
        "seed": optimizer.seed,
        "n_both_init": optimizer.n_both_init,
        "space_fingerprint": _proposal_space_fingerprint(optimizer),
        "sobol_completed": optimizer._proposal_sobol_completed,
        "sobol_generator_state": deepcopy(optimizer._proposal_sobol_state),
        "pending": pending,
    }


def _restore_ax_proposal_state(optimizer, state: Dict, committed_proposals: List[Dict]) -> None:
    """Rebuild from accepted observations plus independently saved proposals.

    Ax's initialization threshold counts good-status generated trials, excluding
    FAILED/ABANDONED. Accepted Sobol observations reduce the rebuilt threshold;
    restored running Sobol arms count toward the remainder. A failed proposal
    is consumed but contributes neither an observation nor an exclusion.
    """
    state = deepcopy(state)
    if "conditional_sampler" in state:
        raise ValueError("Checkpoints from the retired conditional deployment space cannot be resumed")
    identity = {"schema_version": 1, "optimizer_class": type(optimizer).__name__,
                "seed": optimizer.seed, "n_both_init": optimizer.n_both_init,
                "space_fingerprint": _proposal_space_fingerprint(optimizer)}
    for key, expected in identity.items():
        if state.get(key) != expected:
            raise ValueError(f"Proposal checkpoint {key} does not match this optimizer")
    completed = state.get("sobol_completed")
    if type(completed) is not int or not 0 <= completed <= optimizer.n_both_init:
        raise ValueError("Invalid completed Sobol count")
    raw_state = state.get("sobol_generator_state")
    if raw_state is not None:
        if not isinstance(raw_state, dict) or set(raw_state) != {"seed", "init_position"}:
            raise ValueError("Invalid Sobol generator state")
        if any(type(raw_state[key]) is not int or raw_state[key] < 0 for key in raw_state):
            raise ValueError("Invalid Sobol seed or raw draw cursor")
        expected_seed = _expected_sobol_seed(optimizer.seed)
        if raw_state["seed"] != expected_seed:
            raise ValueError("Saved Sobol generator seed does not match the optimizer seed")
    pending = state.get("pending")
    if not isinstance(pending, list) or len(committed_proposals) > len(pending):
        raise ValueError("Committed proposals are not a prefix of the saved batch")
    for item in pending:
        if not isinstance(item, dict) or set(item) != {"parameters", "requested_parameters", "phase"}:
            raise ValueError("Invalid pending proposal record")
        if item["phase"] not in {"sobol", "bo"}:
            raise ValueError("Invalid proposal generation phase")
        optimizer._client.experiment.search_space.validate_membership(item["parameters"])
        if item["parameters"] != item["requested_parameters"]:
            raise ValueError("Checkpoints containing projected deployment proposals cannot be resumed")
    if raw_state is None and ((0 < completed < optimizer.n_both_init)
                              or any(p["phase"] == "sobol" for p in pending)):
        raise ValueError("Sobol progress requires a verified raw cursor and generator seed")
    minimum_draws = completed + sum(p["phase"] == "sobol" for p in pending)
    if raw_state is not None and raw_state["init_position"] < minimum_draws:
        raise ValueError("Sobol raw cursor precedes the recorded proposal progress")

    history = dict(zip(optimizer._eval_ids, optimizer._configs))
    committed_observations = sum(record.get("native_eval_id") in history for record in committed_proposals)
    if completed > len(history) - committed_observations:
        raise ValueError("Completed Sobol count is inconsistent with accepted history")
    seen_ids = set()
    for item, record in zip(pending, committed_proposals):
        eval_id = record.get("native_eval_id")
        if type(eval_id) is not int or eval_id < 0 or eval_id in seen_ids:
            raise ValueError("Invalid or duplicate committed native evaluation ID")
        seen_ids.add(eval_id)
        outcome = record.get("eval_type")
        if outcome not in {"GT", "CM", "GT_FP", "INVALID", "DUPLICATE", "OOM", "CONTEXT_OVERFLOW"}:
            raise ValueError("Unsupported proposal checkpoint outcome")
        requested = record.get("requested_config")
        if requested is not None and _exact_ax_parameters(optimizer, requested) != item["requested_parameters"]:
            raise ValueError("Committed request differs from the saved proposal")
        canonical = _exact_ax_parameters(optimizer, record["canonical_config"])
        if canonical != item["parameters"]:
            raise ValueError("Committed configuration differs from the saved proposal")
        if eval_id in history:
            if _exact_ax_parameters(optimizer, history[eval_id]) != canonical:
                raise ValueError("Committed observation has different parameters from accepted history")
            if item["phase"] == "sobol":
                completed += 1
        elif outcome in {"GT", "CM", "GT_FP"}:
            raise ValueError("Committed successful proposal is absent from accepted history")
    if completed > optimizer.n_both_init:
        raise ValueError("Completed Sobol observations exceed the initialization budget")
    remaining = optimizer.n_both_init - completed
    queue = pending[len(committed_proposals):]
    if any(item["phase"] == "sobol" for item in queue) and remaining == 0:
        raise ValueError("Pending Sobol proposals exceed the initialization budget")
    if sum(item["phase"] == "sobol" for item in queue) > remaining:
        raise ValueError("Too many pending Sobol proposals for the remaining budget")
    if any(item["phase"] == "bo" for item in queue) and remaining:
        raise ValueError("Pending BO proposal precedes completed Sobol initialization")

    # Build into a temporary owner. Validation/restoration failures must leave
    # the warm-started optimizer intact, with no partially replaced client.
    restored = copy(optimizer)
    _build_ax_client(restored, sobol_num_trials=remaining,
                     sobol_init_position=raw_state["init_position"] if raw_state else 0,
                     sobol_seed=raw_state["seed"] if raw_state else None)
    for config, values, eval_id in zip(optimizer._configs, optimizer._obj_values, optimizer._eval_ids):
        _, trial_idx = restored._client.attach_trial(
            parameters=_exact_ax_parameters(restored, config), arm_name=f"warm_eval_{eval_id:04d}")
        restored._client.complete_trial(trial_idx, raw_data=dict(zip(optimizer.objective_names, values)))
    restored_queue = []
    for item in queue:
        phase = item["phase"]
        node = next(node for node in restored._client.generation_strategy._nodes
                    if (node.name.endswith("Sobol")) == (phase == "sobol"))
        run = GeneratorRun(arms=[Arm(parameters=item["parameters"])],
                           generator_key=optimizer._sobol_generator.value if phase == "sobol" else optimizer._bo_generator.value,
                           generation_node_name=node.name)
        trial = restored._client.experiment.new_trial(generator_run=run)
        trial.mark_running(no_runner_required=True)
        restored_queue.append((optimizer._ssops.decode_to_nested(item["parameters"]), trial.index))
    optimizer._client = restored._client
    optimizer._pending_configs = []
    optimizer._pending_trial_indices = []
    optimizer._restored_proposals = restored_queue
    optimizer._proposal_sobol_completed = completed
    optimizer._proposal_sobol_state = raw_state
    logger.info("Restored Ax proposal progress: %s accepted Sobol observations, %s pending proposals, raw cursor %s",
                completed, len(restored_queue), raw_state["init_position"] if raw_state else None)


def _ax_parameter_constraints(search_space: SearchSpace) -> List[str]:
    """Forward the declared inequalities to Ax's native proposal generators."""
    return [
        " + ".join(f"{float(weight)}*{name}" for name, weight in constraint.constraint_dict.items())
        + f" <= {float(constraint.bound)}"
        for constraint in search_space.parameter_constraints
    ]


def _build_ax_client(
    optimizer,
    sobol_num_trials: int,
    sobol_init_position: int = 0,
    sobol_seed: Optional[int] = None,
) -> None:
    """(Re)create ``optimizer._client`` with a given Sobol init budget.

    Called from ``__init__`` with the full YAML ``n_both_init`` budget, and
    from :func:`_warm_start_ax_client_optimizer` with the budget reduced by
    the historical suggestions already consumed. Ax's Sobol GenerationStep
    only counts trials generated by THIS strategy instance — attached
    (warm-started) trials don't count — so without the reduction every
    resume re-emits the same seed-derived Sobol sequence and burns GT evals
    re-evaluating configs that are already in the data.

    ``sobol_init_position`` advances the Sobol sequence so a mid-init resume
    continues at the first never-drawn point of the SAME seed-44 design
    instead of restarting it (SobolGenerator(init_position=...)).
    """
    if (getattr(optimizer.search_space, "_rag_native_metadata", None) is not None
            and optimizer._bo_generator != Generators.BO_MIXED):
        raise ValueError(
            "native_semantic_v1 currently requires ax_qnehvi_mixedgp; "
            "other surrogate transform chains have not been validated for this constrained domain"
        )
    optimizer._sobol_generator = Generators.SOBOL
    if getattr(optimizer.search_space, "_rag_native_metadata", None) is not None:
        from .native_sobol import NativeGenerators
        optimizer._sobol_generator = NativeGenerators.SOBOL
    steps = []
    if sobol_num_trials > 0:
        sobol_kwargs: Dict[str, Any] = {}
        if sobol_init_position > 0:
            sobol_kwargs["init_position"] = int(sobol_init_position)
        if sobol_seed is not None:
            sobol_kwargs["seed"] = int(sobol_seed)
        if optimizer.search_space.parameter_constraints:
            from rag_stack.search_space.native_ax_transforms import native_sobol_transforms
            sobol_kwargs["transforms"] = native_sobol_transforms()
        steps.append(
            GenerationStep(
                generator=optimizer._sobol_generator,
                num_trials=int(sobol_num_trials),
                generator_kwargs=sobol_kwargs or None,
                should_deduplicate=True,
            )
        )
    steps.append(
        GenerationStep(
            generator=optimizer._bo_generator,
            num_trials=-1,
            should_deduplicate=True,
            generator_kwargs={
                "botorch_acqf_class": qLogNoisyExpectedHypervolumeImprovement,
                "torch_device": optimizer._torch_device,
            },
            generator_gen_kwargs=optimizer._generator_gen_kwargs,
        )
    )
    optimizer._client = AxClient(
        random_seed=optimizer.seed,
        generation_strategy=GenerationStrategy(
            name=optimizer._gs_name, steps=steps
        ),
        verbose_logging=False,
    )
    optimizer._client.create_experiment(
        name=optimizer._experiment_name,
        parameters=_search_space_to_ax_parameters(optimizer.search_space),
        objectives={
            obj["objective_name"]: ObjectiveProperties(
                minimize=False,
                threshold=float(obj["ref_point"]),
            )
            for obj in optimizer.objectives
        },
    )
    if optimizer.search_space.parameter_constraints or getattr(optimizer.search_space, "_rag_native_metadata", None) is not None:
        # AxClient's legacy parameter-dict parser drops ChoiceParameter's
        # explicit log_scale=False. Keep the declared numeric coordinates and
        # constraints through Experiment's public SearchSpace setter instead.
        optimizer._client.experiment.search_space = optimizer.search_space.clone()


def _warm_start_ax_client_optimizer(
    optimizer: "AxQNEHVI",
    evaluations: List[Dict],
    log_label: str,
) -> None:
    """Inject historical complete trials into an AxClient-backed optimizer.

    Before attaching, the client is REBUILT with its Sobol init budget
    shrunk by the number of suggestions the historical run already
    consumed: the YAML ``n_both_init`` is the project's TOTAL init budget,
    so a resume must only draw the still-missing init points (continuing
    the same Sobol sequence via ``init_position``) and then hand over to
    real BO — never replay init configs that are already evaluated.
    """
    loaded = 0
    skipped = 0
    optimizer._pending_trial_indices = []
    optimizer._pending_configs = []
    _initialize_proposal_progress(optimizer)

    candidates = [
        ev for ev in evaluations
        if ev.get("config")
        and all(
            name in (ev.get("objectives") or {})
            for name in optimizer.objective_names
        )
    ]
    if candidates:
        # Legacy checkpoint fallback only: accepted IDs cannot reveal a trailing
        # failure, extra rejected raw draws, or an already generated pending
        # batch. An explicit proposal checkpoint replaces this approximation.
        consumed = min(
            int(optimizer.n_both_init),
            max(int(ev.get("eval_id", -1)) for ev in candidates) + 1,
        )
        remaining = int(optimizer.n_both_init) - consumed
        # Compatibility fallback for projects without an explicit proposal
        # checkpoint. restore_proposal_state replaces this inferred progress.
        optimizer._proposal_sobol_completed = consumed
        _build_ax_client(
            optimizer,
            sobol_num_trials=remaining,
            sobol_init_position=consumed if remaining > 0 else 0,
        )
        logger.info(
            f"{log_label}.warm_start: rebuilt client for resume — "
            f"Sobol init {optimizer.n_both_init} total, {consumed} consumed, "
            f"{remaining} remaining; everything after is BO"
        )

    for ev in sorted(evaluations, key=lambda e: int(e.get("eval_id", -1))):
        cfg = ev.get("config")
        objectives = ev.get("objectives") or {}
        eval_id = int(ev.get("eval_id", -1))
        if not cfg or not all(name in objectives for name in optimizer.objective_names):
            skipped += 1
            continue

        try:
            params = _active_ax_parameters(optimizer._ssops, cfg)
            raw_data = {
                name: _scalar_objective_value(objectives[name])
                for name in optimizer.objective_names
            }
            _, trial_idx = optimizer._client.attach_trial(
                parameters=params,
                arm_name=f"warm_eval_{eval_id:04d}",
            )
            optimizer._client.complete_trial(trial_idx, raw_data=raw_data)
        except Exception as e:  # noqa: BLE001
            skipped += 1
            logger.warning(
                f"{log_label}.warm_start: skipped eval_{eval_id:04d}: {e}"
            )
            continue

        optimizer._configs.append(cfg)
        optimizer._obj_values.append(
            [raw_data[name] for name in optimizer.objective_names]
        )
        optimizer._eval_ids.append(eval_id)
        loaded += 1

    if loaded == 0 and evaluations:
        raise RuntimeError(
            f"{log_label}.warm_start could not load any complete historical trials"
        )
    logger.info(
        f"{log_label}.warm_start: loaded {loaded} historical trials"
        + (f", skipped {skipped}" if skipped else "")
    )


class AxQNEHVI(BaseOptimizer):
    """Non-decoupled qNEHVI baseline via Ax's ``AxClient``.

    The acquisition function is explicitly pinned to
    ``qLogNoisyExpectedHypervolumeImprovement`` (qLogNEHVI) — the log-space
    variant BoTorch now recommends over the original
    ``qNoisyExpectedHypervolumeImprovement`` (qNEHVI) for numerical stability.
    Same family ("NEHVI"), so the class name still fits; see arxiv 2310.20708.

    We build the ``GenerationStrategy`` ourselves instead of relying on
    ``AxClient``'s auto-pick — otherwise the acquisition function would only
    be implicitly selected and could change when Ax's defaults move.

    Every ``suggest()`` returns all objective names, so the runner evaluates all
    objectives and counts it as a GT call. ``cm`` stays 0.

    Args:
        config_space: Ax ``SearchSpace`` (supports hierarchical via
            ``ChoiceParameter.dependents``).
        objectives: List of dicts with keys ``objective_name``, ``cost``,
            ``ref_point``. ``ref_point`` is forwarded as the ``ObjectiveProperties``
            threshold (qLogNEHVI needs one per objective to bound the reference
            hypervolume).
        seed: Random seed passed to ``AxClient``.
        n_both_init: Optional override for the both-objective init count
            (Ax's Sobol step budget). ``None`` (default) → fall back to Ax's
            own rule (``calculate_num_initialization_trials`` = ``max(5, 2·dim)``
            when the total budget is unknown). Pass an explicit int in YAML
            (``params: {n_both_init: 10}``) to match other optimizers' init
            budgets for fair benchmark comparison. Named ``n_both_init`` for
            cross-optimizer parameter consistency — every optimizer in
            rag-stack exposes its init-batch size under this kwarg.
    """

    def __init__(
        self,
        config_space: SearchSpace,
        objectives: List[dict],
        seed: int = 42,
        n_both_init: Optional[int] = None,
        num_restarts: Optional[int] = None,
        raw_samples: Optional[int] = None,
        use_mtgp: bool = False,
        use_gpu: bool = True,
        ssops: Optional[AxSearchSpaceOps] = None,
    ):
        self.search_space = config_space
        self.objectives = objectives
        self.seed = seed
        self.objective_names: List[str] = [obj["objective_name"] for obj in objectives]
        self.objective_costs: Dict[str, float] = {
            obj["objective_name"]: float(obj.get("cost", 1.0)) for obj in objectives
        }
        # SearchSpace adapter — owns flat→nested decoding. Defaults to the
        # generic ``AxSearchSpaceOps`` (handles 1-seg / 2-seg / branch-label
        # collapse). Callers running RAG schemas with ``vectordb__``/
        # ``corpus__`` namespace deviations should pass a ``RagSearchSpace``.
        self._ssops: AxSearchSpaceOps = (
            ssops if ssops is not None else AxSearchSpaceOps(config_space)
        )

        # GPU device routing. Passed through to BoTorchGenerator below; Ax
        # internally creates some CPU tensors in its transformation layer
        # that ``torch.set_default_device`` doesn't cover, so we set the
        # device explicitly on the generator's surrogate/acquisition.
        # ``default_tkwargs`` is the project-global helper: auto-detects
        # CUDA, falls back to CPU, and downgrades user-asked-cuda to CPU
        # cleanly when CUDA is absent.
        self._torch_device = default_tkwargs(prefer_gpu=use_gpu)["device"]

        if n_both_init is None:
            n_both_init = calculate_num_initialization_trials(
                num_tunable_parameters=len(config_space.parameters),
                num_trials=None,
                use_batch_trials=False,
            )
            init_source = "Ax default"
        else:
            init_source = "user-set"
        n_both_init = int(n_both_init)

        # Forward acqf-optimizer budget knobs to BoTorch's optimize_acqf.
        # Path: GenerationStep.generator_gen_kwargs["model_gen_options"]
        # ["optimizer_kwargs"] -> Acquisition.optimize(optimizer_options=...)
        # -> optimize_acqf(num_restarts=..., raw_samples=...). When both are
        # None (default), Ax/BoTorch's own defaults apply unchanged.
        optimizer_kwargs: Dict[str, Any] = {}
        if num_restarts is not None:
            optimizer_kwargs["num_restarts"] = int(num_restarts)
        if raw_samples is not None:
            optimizer_kwargs["raw_samples"] = int(raw_samples)
        generator_gen_kwargs = (
            {"model_gen_options": {"optimizer_kwargs": optimizer_kwargs}}
            if optimizer_kwargs
            else {}
        )

        # Surrogate selector. Default = Ax's BOTORCH_MODULAR which auto-picks
        # per-outcome SingleTaskGP (ModelListGP). ``use_mtgp=True`` swaps to
        # ST_MTGP — same ModularBoTorchGenerator but with MBM_MTGP transforms
        # that augment X with a task-feature dim and route to a single
        # MultiTaskGP across outcomes. Useful for testing whether tying
        # objectives together via an MTGP helps on small-N MOO.
        bo_generator = Generators.ST_MTGP if use_mtgp else Generators.BOTORCH_MODULAR
        gs_name = "sobol+stmtgp+qlognehvi" if use_mtgp else "sobol+qlognehvi"
        self._use_mtgp = bool(use_mtgp)

        # n_both_init is the controller's Phase 1 init-batch size. For Ax
        # that's the Sobol step's budget — once the Phase 1 batch is
        # consumed, the GenerationStrategy automatically transitions to BO.
        self.n_both_init: int = n_both_init

        # Client-construction attrs, kept so warm_start can REBUILD the
        # client with a reduced Sobol budget on resume (see _build_ax_client).
        self._bo_generator = bo_generator
        self._gs_name = gs_name
        self._generator_gen_kwargs = generator_gen_kwargs
        self._experiment_name = "ax_qnehvi_baseline"
        _build_ax_client(self, sobol_num_trials=n_both_init)

        # Tracking for Pareto extraction (kept independently of Ax's internal
        # data so we can return (configs, obj_dicts, eval_ids) in our format).
        self._configs: List[dict] = []
        self._obj_values: List[List[float]] = []
        self._eval_ids: List[int] = []

        # Pending trial state — list to support batch suggest() in Phase 1
        # (single-element list in Phase 2's iterative loop).
        self._pending_trial_indices: List[int] = []
        self._pending_configs: List[dict] = []
        _initialize_proposal_progress(self)

        logger.info(
            f"AxQNEHVI: dim={len(config_space.parameters)}, seed={seed}, "
            f"objectives={self.objective_names}, "
            f"acquisition=qLogNoisyExpectedHypervolumeImprovement, "
            f"surrogate={'MTGP (Generators.ST_MTGP)' if self._use_mtgp else 'SingleTaskGP (Generators.BOTORCH_MODULAR)'}, "
            f"n_both_init={n_both_init} ({init_source}), "
            f"thresholds={[o['ref_point'] for o in objectives]}, "
            f"device={self._torch_device}"
        )

    # ------------------------------------------------------------------
    # BaseOptimizer interface
    # ------------------------------------------------------------------

    def suggest(self, n_suggestions: int = 1) -> Tuple[Optional[List[dict]], Optional[List[str]]]:
        """Ask Ax for the next ``n_suggestions`` configurations (all objectives = GT).

        Ax's ``get_next_trial()`` is single-trial; we loop to deliver a batch,
        and stash the pending trial indices in order so ``add_objectives``
        can complete them positionally.
        """
        return _suggest_ax_proposals(self, n_suggestions)

    def add_objectives(
        self,
        x: List[dict],
        obj_dict: Dict[str, List],
        eval_ids: Optional[List[int]] = None,
    ) -> None:
        """Tell Ax the objective values for every pending trial in this batch.

        Aligns ``x`` to ``_pending_trial_indices`` by Python object identity
        against ``_pending_configs`` (controller passes back the same dict
        objects it received from ``suggest()``). Any pending trial whose
        config is not in ``x`` is treated as invalid and abandoned — without
        this, Ax leaves it RUNNING forever and the next batch's positional
        alignment is wrong.
        """
        if not self._pending_trial_indices:
            logger.warning("AxQNEHVI.add_objectives called without pending trials; skipping")
            return

        n_pending = len(self._pending_trial_indices)
        n_results = len(x)
        if n_results > n_pending:
            raise ValueError(
                f"AxQNEHVI: got {n_results} results but only {n_pending} pending trials"
            )

        completed_positions: set = set()
        for i in range(n_results):
            pos = next(
                (j for j, pc in enumerate(self._pending_configs)
                 if pc is x[i] and j not in completed_positions),
                None,
            )
            if pos is None:
                raise ValueError(
                    f"AxQNEHVI: result config #{i} (id={id(x[i])}) not found in "
                    f"pending list — controller must pass back the same dict objects "
                    f"returned by suggest()"
                )
            completed_positions.add(pos)
            trial_idx = self._pending_trial_indices[pos]

            # Coalesce composite dicts ({"combined": 0.7, "bleu": 0.5, ...}) to scalars.
            raw_data: Dict[str, float] = {}
            for name in self.objective_names:
                val = obj_dict[name][i]
                scalar = val["combined"] if isinstance(val, dict) else val
                raw_data[name] = float(scalar)

            self._client.complete_trial(trial_idx, raw_data=raw_data)
            if _is_sobol_run(self._client.experiment.trials[trial_idx].generator_run):
                self._proposal_sobol_completed += 1

            self._configs.append(x[i])
            self._obj_values.append([raw_data[n] for n in self.objective_names])
            self._eval_ids.append(eval_ids[i] if eval_ids else -1)

        # Abandon any pending trials whose configs were invalid (didn't come
        # back in x). Otherwise Ax keeps them as RUNNING — the GP fit
        # treats RUNNING trials as pending observations and qLogNEHVI's
        # noisy-resample branch may waste budget on them.
        for j, trial_idx in enumerate(self._pending_trial_indices):
            if j not in completed_positions:
                try:
                    self._client.abandon_trial(trial_idx)
                    logger.info(
                        f"AxQNEHVI: abandoned trial {trial_idx} (config marked INVALID by controller)"
                    )
                except Exception as e:
                    logger.warning(
                        f"AxQNEHVI: failed to abandon trial {trial_idx}: {e}"
                    )

        self._pending_trial_indices = []
        self._pending_configs = []

    def warm_start(self, evaluations: List[Dict]) -> None:
        _warm_start_ax_client_optimizer(self, evaluations, "AxQNEHVI")

    def export_proposal_state(self) -> Dict:
        return _export_ax_proposal_state(self)

    def restore_proposal_state(self, state: Dict, *, committed_proposals: List[Dict]) -> None:
        _restore_ax_proposal_state(self, state, committed_proposals)

    def get_pareto(self) -> Tuple[List[dict], List[Dict[str, float]], List[int]]:
        if not self._configs:
            return [], [], []

        obj_arr = np.array(self._obj_values)
        mask = _pareto_mask(obj_arr)
        n = len(self._configs)
        pareto_configs = [self._configs[i] for i in range(n) if mask[i]]
        pareto_objs = [
            {name: self._obj_values[i][j] for j, name in enumerate(self.objective_names)}
            for i in range(n) if mask[i]
        ]
        pareto_eval_ids = [self._eval_ids[i] for i in range(n) if mask[i]]
        return pareto_configs, pareto_objs, pareto_eval_ids
