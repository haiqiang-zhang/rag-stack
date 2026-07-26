"""Optimizer-owned deployment modes used in the paper baselines."""

import pytest
import yaml

from rag_stack.config_validator import ConfigValidator
from rag_stack.search_space.rag_search_space import RagSearchSpace
from tests import REPO_ROOT


@pytest.fixture
def full_config():
    path = REPO_ROOT / "configs/paper/dragonball_fully_symmetric.yaml"
    return yaml.safe_load(path.read_text())


def owner_errors(config):
    validator = ConfigValidator(config, check_model_cache=False)
    validator._check_system_space_owner()
    return validator.errors


@pytest.mark.parametrize("encoding", ["projection", "conditional"])
def test_retired_full_space_encodings_fail_before_optimization(full_config, encoding):
    full_config["system"]["system_design_space"]["deployment_encoding"] = encoding
    assert any("deployment_encoding" in error for error in owner_errors(full_config))
    with pytest.raises(ValueError, match="deployment_encoding"):
        RagSearchSpace.from_yaml(full_config)


@pytest.mark.parametrize("conflict", ["gpu_layout", "deployment_preset", "batch_preset", "num_gpus_generator"])
def test_validator_rejects_conflicting_full_space_coordinates(full_config, conflict):
    full_config["system"]["system_design_space"][conflict] = [1, 2]
    assert any(conflict in error for error in owner_errors(full_config))


@pytest.mark.parametrize("block", ["system_design_space", "measured_search_space"])
def test_full_space_defaults_to_native_encoding(full_config, block):
    explicit = RagSearchSpace.from_yaml(full_config).ss
    system = full_config["system"]
    design = system.pop("system_design_space")
    del design["deployment_encoding"]
    system[block] = design
    assert not owner_errors(full_config)
    implicit = RagSearchSpace.from_yaml(full_config).ss
    assert implicit.parameters == explicit.parameters
    assert implicit.parameter_constraints == explicit.parameter_constraints


@pytest.mark.parametrize("specify_layout", [False, True], ids=["implicit", "gpu_layout"])
def test_optimizer_owned_search_requires_preset_or_full(full_config, specify_layout):
    design = full_config["system"]["system_design_space"]
    del design["deployment_space"], design["deployment_encoding"]
    if specify_layout:
        design["gpu_layout"] = ["layout_0000", "layout_0001"]
    expected = "gpu_layout" if specify_layout else "deployment_preset"
    assert any(expected in error for error in owner_errors(full_config))
    with pytest.raises(ValueError, match=expected):
        RagSearchSpace.from_yaml(full_config)


def test_full_space_requires_native_parameters(full_config):
    del full_config["system"]["parameter_encoding"]
    del full_config["system"]["system_design_space"]["deployment_encoding"]
    assert any("parameter_encoding" in error for error in owner_errors(full_config))
    with pytest.raises(ValueError, match="parameter_encoding"):
        RagSearchSpace.from_yaml(full_config)


def test_cost_model_owner_uses_its_own_deployment_space(full_config):
    system = full_config["system"]
    system.update(system_space_owner="cost_model", performance_source="cost_model")
    system["system_design_space"]["deployment_encoding"] = "conditional"
    with_optimizer_settings = RagSearchSpace.from_yaml(full_config).ss
    del system["system_design_space"], system["parameter_encoding"]
    cost_model_space = RagSearchSpace.from_yaml(full_config).ss
    assert with_optimizer_settings.parameters == cost_model_space.parameters
    assert with_optimizer_settings.parameter_constraints == cost_model_space.parameter_constraints
