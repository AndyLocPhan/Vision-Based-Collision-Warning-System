"""
Unit Test Suite for VFCWS Configuration Manager

"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
import pytest
import yaml

from src.config.config_manager import ConfigManager
from src.warning.engine import WarningEngineConfig
from src.warning.ttc_policy import TtcPolicyConfig


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def sample_config_dict() -> Dict[str, Any]:
    """Provides a complete configuration mapping for synthetic test files."""
    return {
        "camera": {
            "fps": 10.0,
            "fx_native": 718.856,
            "cx_native": 607.1928,
            "baseline_m": 0.54,
            "reference_width": 1242.0,
        },
        "detector": {
            "weights_path": "models/yolo_weights_2.pt",
            "conf_threshold": 0.10,
        },
        "tracker": {
            "high_thresh": 0.45,
            "low_thresh": 0.10,
            "match_thresh": 0.70,
            "max_lost_frames": 15,
        },
        "depth": {
            "contact_patch_ratio": 0.30,
            "min_depth_m": 1.5,
            "max_depth_m": 80.0,
        },
        "lane_filter": {
            "lane_width_m": 3.60,
            "lateral_offset_m": 0.0,
        },
        "kinematics": {
            "window_size": 6,
            "min_samples": 3,
            "max_ttc": 12.0,
            "max_jump_m": 2.5,
            "closing_thresh_mps": 0.15,
        },
        "policy": {
            "ttc_high_s": 4.0,
            "ttc_medium_s": 6.0,
            "ttc_low_s": 8.0,
            "dist_high_m": 8.0,
            "dist_medium_m": 12.0,
            "dist_low_m": 16.0,
            "closing_threshold_mps": 0.20,
        },
        "warning_engine": {
            "min_activation_frames": 3,
            "min_deescalation_frames": 4,
            "hold_duration_sec": 0.75,
            "enable_audio_alerts": False,
        },
        "display": {
            "window_name": "VFCWS Test Display",
            "show_epipolar": False,
        },
    }


# -----------------------------------------------------------------------------
# Unit Tests (UT-CFG-01 through UT-CFG-09)
# -----------------------------------------------------------------------------

def test_UT_CFG_01_default_configuration_resolution() -> None:
    """
    UT-CFG-01: Initialize ConfigManager without specifying a config_path argument. 

    """
    cfg = ConfigManager()

    # config_path points to parameters_config.yaml
    assert cfg.config_path.name == "parameters_config.yaml"

    # Internal configuration dictionary is non-empty
    assert isinstance(cfg._raw_config, dict)
    assert len(cfg._raw_config) > 0

    # Camera section exists with fps entry
    assert "camera" in cfg._raw_config
    assert "fps" in cfg.camera
    assert isinstance(cfg.camera["fps"], (int, float))


def test_UT_CFG_02_alternative_json_configuration_ingestion(tmp_path: Path) -> None:
    """
    UT-CFG-02: Initialize ConfigManager with a valid JSON configuration file. 

    """
    json_data = {
        "camera": {"fps": 15.0},
        "detector": {"conf_threshold": 0.25},
        "policy": {"ttc_high_s": 4.5},
    }
    json_file = tmp_path / "custom_config.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(json_data, f)

    cfg = ConfigManager(config_path=json_file)

    # Successfully loads JSON file and matches path
    assert cfg.config_path == json_file

    # camera fps equals 15.0
    assert cfg.camera["fps"] == 15.0

    # detector conf_threshold equals 0.25
    assert cfg.detector["conf_threshold"] == 0.25

    # policy ttc_high_s equals 4.5
    assert cfg._raw_config["policy"]["ttc_high_s"] == 4.5


def test_UT_CFG_03_file_non_existence_error_handling(tmp_path: Path) -> None:
    """
    UT-CFG-03: Initialize ConfigManager with a path to a non-existent configuration file

    """
    missing_path = tmp_path / "non_existent_config.yaml"

    with pytest.raises(FileNotFoundError) as exc_info:
        ConfigManager(config_path=missing_path)

    error_msg = str(exc_info.value)
    assert "Configuration file not found" in error_msg
    assert str(missing_path.resolve()) in error_msg


def test_UT_CFG_04_unsupported_file_extension_rejection(tmp_path: Path) -> None:
    """
    UT-CFG-04: Initialize ConfigManager with an unsupported file extension. 
    """
    unsupported_file = tmp_path / "test_config.xml"
    unsupported_file.write_text(
        "<config><fps>10</fps></config>", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        ConfigManager(config_path=unsupported_file)

    error_msg = str(exc_info.value)
    assert "Unsupported configuration format '.xml'" in error_msg
    assert "Expected .yaml, .yml, or .json" in error_msg


def test_UT_CFG_05_invalid_root_mapping_rejection(tmp_path: Path) -> None:
    """
    UT-CFG-05: Initialize ConfigManager with a file whose root structure is a list instead of a key-value mapping. 
    """
    invalid_file = tmp_path / "invalid_root.yaml"
    with open(invalid_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(["item1", "item2", "item3"], f)

    with pytest.raises(ValueError) as exc_info:
        ConfigManager(config_path=invalid_file)

    error_msg = str(exc_info.value)
    assert "Invalid configuration format" in error_msg
    assert "Root must be a key-value mapping" in error_msg


def test_UT_CFG_06_subsystem_properties_access_and_fallback(tmp_path: Path) -> None:
    """
    UT-CFG-06: Access subsystem properties on populated and sparse configuration dictionaries. 

    """
    sparse_data = {
        "camera": {"fps": 10.0},
        "detector": {"conf_threshold": 0.10},
    }
    sparse_file = tmp_path / "sparse_config.yaml"
    with open(sparse_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(sparse_data, f)

    cfg = ConfigManager(config_path=sparse_file)

    # Populated sections return expected dictionaries
    assert cfg.camera == {"fps": 10.0}
    assert cfg.detector == {"conf_threshold": 0.10}

    # Omitted sections return empty dictionary {} without raising KeyError
    assert cfg.tracker == {}
    assert cfg.depth == {}
    assert cfg.lane_filter == {}
    assert cfg.kinematics == {}
    assert cfg.display == {}


def test_UT_CFG_07_typed_dataclass_ttc_policy_config(
    tmp_path: Path, sample_config_dict: Dict[str, Any]
) -> None:
    """
    UT-CFG-07: Construct TtcPolicyConfig via get_policy_config() from explicit values and fallback defaults.
    """
    # Verify custom values construction
    custom_file = tmp_path / "custom_policy.yaml"
    with open(custom_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(sample_config_dict, f)

    cfg_custom = ConfigManager(config_path=custom_file)
    policy_custom = cfg_custom.get_policy_config()

    assert isinstance(policy_custom, TtcPolicyConfig)
    assert policy_custom.ttc_high_s == 4.0
    assert policy_custom.ttc_medium_s == 6.0
    assert policy_custom.ttc_low_s == 8.0
    assert policy_custom.dist_high_m == 8.0
    assert policy_custom.dist_medium_m == 12.0
    assert policy_custom.dist_low_m == 16.0
    assert policy_custom.closing_threshold_mps == 0.20
    assert isinstance(policy_custom.ttc_high_s, float)
    assert isinstance(policy_custom.closing_threshold_mps, float)

    # Verify fallback defaults when policy section is empty
    empty_file = tmp_path / "empty_policy.yaml"
    with open(empty_file, "w", encoding="utf-8") as f:
        yaml.safe_dump({"policy": {}}, f)

    cfg_empty = ConfigManager(config_path=empty_file)
    policy_default = cfg_empty.get_policy_config()

    assert isinstance(policy_default, TtcPolicyConfig)
    assert policy_default.ttc_high_s == 5.0
    assert policy_default.ttc_medium_s == 7.0
    assert policy_default.ttc_low_s == 10.0
    assert policy_default.dist_high_m == 10.0
    assert policy_default.dist_medium_m == 15.0
    assert policy_default.dist_low_m == 20.0
    assert policy_default.closing_threshold_mps == 0.15
    assert isinstance(policy_default.ttc_high_s, float)


def test_UT_CFG_08_typed_dataclass_warning_engine_config(
    tmp_path: Path, sample_config_dict: Dict[str, Any]
) -> None:
    """
    UT-CFG-08: Construct WarningEngineConfig via get_warning_engine_config() from explicit values.

    """
    # 1. Verify custom values construction and typing
    custom_file = tmp_path / "custom_engine.yaml"
    with open(custom_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(sample_config_dict, f)

    cfg_custom = ConfigManager(config_path=custom_file)
    engine_custom = cfg_custom.get_warning_engine_config()

    assert isinstance(engine_custom, WarningEngineConfig)
    assert engine_custom.min_activation_frames == 3
    assert isinstance(engine_custom.min_activation_frames, int)
    assert engine_custom.min_deescalation_frames == 4
    assert isinstance(engine_custom.min_deescalation_frames, int)
    assert engine_custom.hold_duration_sec == 0.75
    assert isinstance(engine_custom.hold_duration_sec, float)
    assert engine_custom.enable_audio_alerts is False
    assert isinstance(engine_custom.enable_audio_alerts, bool)

    # Verify fallback defaults when warning_engine section is empty
    empty_file = tmp_path / "empty_engine.yaml"
    with open(empty_file, "w", encoding="utf-8") as f:
        yaml.safe_dump({"warning_engine": {}}, f)

    cfg_empty = ConfigManager(config_path=empty_file)
    engine_default = cfg_empty.get_warning_engine_config()

    assert isinstance(engine_default, WarningEngineConfig)
    assert engine_default.min_activation_frames == 2
    assert isinstance(engine_default.min_activation_frames, int)
    assert engine_default.min_deescalation_frames == 2
    assert isinstance(engine_default.min_deescalation_frames, int)
    assert engine_default.hold_duration_sec == 0.50
    assert isinstance(engine_default.hold_duration_sec, float)
    assert engine_default.enable_audio_alerts is True
    assert isinstance(engine_default.enable_audio_alerts, bool)


def test_UT_CFG_09_runtime_cli_argument_overrides(
    tmp_path: Path, sample_config_dict: Dict[str, Any]
) -> None:
    """
    UT-CFG-09: Apply command-line argument overrides via override_with_cli_args().

    """
    base_file = tmp_path / "base_config.yaml"
    with open(base_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(sample_config_dict, f)

    cfg = ConfigManager(config_path=base_file)

    mock_args = SimpleNamespace(
        fps=20.0,
        weights="custom/yolo_weights.pt",
        conf=0.35,
        other_param=None,
    )

    cfg.override_with_cli_args(mock_args)

    # Overridden values updated with expected types
    assert cfg.camera["fps"] == 20.0
    assert isinstance(cfg.camera["fps"], float)

    assert cfg.detector["weights_path"] == "custom/yolo_weights.pt"
    assert isinstance(cfg.detector["weights_path"], str)

    assert cfg.detector["conf_threshold"] == 0.35
    assert isinstance(cfg.detector["conf_threshold"], float)

    # Unpassed sections/keys remain unaffected
    assert cfg.tracker["max_lost_frames"] == 15
    assert cfg.kinematics["window_size"] == 6
