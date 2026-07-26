"""Host deployment configuration, placement geometry and CM consumers."""
import pytest

from rag_stack.config_validator import ConfigValidator


def _measured_config_for_gpu_bounds(n_gpus: int, min_gpus: int, max_gpus: int) -> dict:
    return {
        "global": {"eval_backend": "static_gt"},
        "system": {
            "performance_source": "measured",
            "cm_search_space": {
                "min_num_gpus": min_gpus,
                "max_num_gpus": max_gpus,
                "max_num_gpus_per_stage": 2,
            },
            "deployment_presets": {"fixed": {"placement": "collocated", "num_gpus": {"generator": 1}}},
            "system_design_space": {
                "deployment_preset": ["fixed"],
                "available_gpus": [f"cuda:{i}" for i in range(n_gpus)],
                "batch_size_request": [4, 8],
            },
        },
    }


def test_measured_gpu_bounds_validator_uses_available_gpu_count():
    # GPU-bounds checks live on the system-space-owner axis now (they are
    # about WHO owns the deployment space, not where perf numbers come from).
    ok = ConfigValidator(_measured_config_for_gpu_bounds(8, 2, 8))
    ok._check_system_space_owner()
    assert not any("max_num_gpus" in e for e in ok.errors)

    bad = ConfigValidator(_measured_config_for_gpu_bounds(2, 1, 4))
    bad._check_system_space_owner()
    assert any("len(system.available_gpus)=2" in e for e in bad.errors)


def test_cost_model_gpu_bounds_are_not_limited_by_available_gpus():
    cfg = _measured_config_for_gpu_bounds(2, 8, 16)
    cfg["system"]["performance_source"] = "cost_model"

    validator = ConfigValidator(cfg)
    validator._check_system_space_owner()

    assert not any("available_gpus" in e for e in validator.errors)


def test_measured_preset_search_exposes_timeout_and_excludes_hardware_inventory():
    from rag_stack.search_space.system import extract_system_design_params

    cfg = _measured_config_for_gpu_bounds(2, 1, 2)
    cfg["system"]["system_design_space"].update({
        "batch_size_decode": [8, 32],
        "dynamic_batch_timeout_s": [0.002, 0.01],
        "vllm_kv_cache_dtype": "auto",
    })

    params = extract_system_design_params(
        cfg,
        lambda name, value: (name, value),
    )
    names = [name for name, _value in params]

    assert "system__dynamic_batch_timeout_s" in names
    assert "system__available_gpus" not in names


def test_disaggregated_generator_parallelism_is_role_local():
    from rag_stack.system_layout import (
        engine_parallelism,
        engine_role_parallelism,
        generator_pd_info,
    )

    system_config = {
        "layout": {
            "engines": {
                "generator": {
                    "pd_serving": "disagg_pd",
                    "devices": [
                        "cuda:0", "cuda:1", "cuda:2",
                        "cuda:3", "cuda:4", "cuda:5",
                    ],
                    "num_chips": 6,
                    "generator_prefill": {
                        "devices": ["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
                        "num_chips": 4,
                        "tp": 2,
                        "pp": 2,
                    },
                    "generator_decode": {
                        "devices": ["cuda:4", "cuda:5"],
                        "num_chips": 2,
                        "tp": 1,
                        "pp": 2,
                    },
                }
            }
        }
    }

    with pytest.raises(ValueError):
        engine_parallelism(system_config, "generator")

    assert engine_role_parallelism(system_config, "generator", "prefill") == (2, 2)
    assert engine_role_parallelism(system_config, "generator", "decode") == (1, 2)
    assert (
        generator_pd_info(system_config)["pd_layout"]
        == "1p1d_prefill_tp2pp2_decode_tp1pp2"
    )


def test_cm_fixed_generator_parallelism_reads_disagg_stage_roles():
    from rag_stack.cost_model.llm_sim.genz_adapter import (
        resolve_fixed_generator_parallelism,
    )

    pipeline_config = {
        "system": {
            "layout": {
                "engines": {
                    "generator": {
                        "pd_serving": "disagg_pd",
                        "devices": [
                            "cuda:0", "cuda:1", "cuda:2",
                            "cuda:3", "cuda:4", "cuda:5",
                        ],
                        "generator_prefill": {
                            "devices": ["cuda:0", "cuda:1", "cuda:2", "cuda:3"],
                            "tp": 2,
                            "pp": 2,
                        },
                        "generator_decode": {
                            "devices": ["cuda:4", "cuda:5"],
                            "tp": 1,
                            "pp": 2,
                        },
                    }
                }
            }
        }
    }

    assert resolve_fixed_generator_parallelism(pipeline_config) is None
    assert resolve_fixed_generator_parallelism(pipeline_config, "generator_prefill") == (2, 2)
    assert resolve_fixed_generator_parallelism(pipeline_config, "generator_decode") == (1, 2)


def test_system_layout_decode_batch_defaults_and_floor():
    from rag_stack.system_layout import decode_batch, dynamic_batch_timeout_s

    assert decode_batch({"batch_size_request": 8}) == 8
    assert decode_batch({
        "batch_size_request": 8,
        "batch_size_decode": 32,
    }) == 32
    assert decode_batch({
        "batch_size_request": 8,
        "batching": {"decode": 4},
    }) == 8
    assert dynamic_batch_timeout_s({
        "batch_size_request": 8,
        "batching": {"dynamic_timeout_s": 0.01},
    }) == pytest.approx(0.01)
    assert dynamic_batch_timeout_s({
        "batch_size_request": 8,
        "batching": {"dynamic_timeout_s": -1},
    }) == 0.0
