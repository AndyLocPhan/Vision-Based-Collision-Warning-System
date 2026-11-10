"""
Configuration Manager Module.

Loads, validates, and manages configuration parameters from YAML or JSON files,
exposing typed dataclass instances for all pipeline subsystems.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml

from src.warning.engine import WarningEngineConfig
from src.warning.ttc_policy import TtcPolicyConfig


class ConfigManager:
    """
    Centralized configuration manager for the VFCWS application.
    Parses configuration files (.yaml, .yml, or .json) and provides
    subsystem-specific dictionaries and typed configuration dataclasses.
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None) -> None:
        if config_path is None:
            # Default to default_config.yaml in the same folder as this module
            config_path = Path(__file__).parent / "parameters_config.yaml"

        self.config_path = Path(config_path)
        self._raw_config: Dict[str, Any] = self._load_file(self.config_path)

    def _load_file(self, file_path: Path) -> Dict[str, Any]:
        """Loads and parses a YAML or JSON configuration file."""
        if not file_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {file_path.resolve()}")

        suffix = file_path.suffix.lower()
        with open(file_path, "r", encoding="utf-8") as f:
            if suffix in (".yaml", ".yml"):
                data = yaml.safe_load(f)
            elif suffix == ".json":
                data = json.load(f)
            else:
                raise ValueError(
                    f"Unsupported configuration format '{suffix}'. Expected .yaml, .yml, or .json"
                )

        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid configuration format in {file_path}. Root must be a key-value mapping.")

        return data

    # -----------------------------------------------------------------
    # Subsystem Section Accessors
    # -----------------------------------------------------------------

    @property
    def camera(self) -> Dict[str, Any]:
        return self._raw_config.get("camera", {})

    @property
    def detector(self) -> Dict[str, Any]:
        return self._raw_config.get("detector", {})

    @property
    def tracker(self) -> Dict[str, Any]:
        return self._raw_config.get("tracker", {})

    @property
    def depth(self) -> Dict[str, Any]:
        return self._raw_config.get("depth", {})

    @property
    def lane_filter(self) -> Dict[str, Any]:
        return self._raw_config.get("lane_filter", {})

    @property
    def kinematics(self) -> Dict[str, Any]:
        return self._raw_config.get("kinematics", {})

    @property
    def display(self) -> Dict[str, Any]:
        return self._raw_config.get("display", {})

    # -----------------------------------------------------------------
    # Typed Configuration Constructors for Subsystems
    # -----------------------------------------------------------------

    def get_policy_config(self) -> TtcPolicyConfig:
        """Constructs a validated TtcPolicyConfig dataclass instance."""
        section = self._raw_config.get("policy", {})
        return TtcPolicyConfig(
            ttc_high_s=float(section.get("ttc_high_s", 5.0)),
            ttc_medium_s=float(section.get("ttc_medium_s", 7.0)),
            ttc_low_s=float(section.get("ttc_low_s", 10.0)),
            dist_high_m=float(section.get("dist_high_m", 10.0)),
            dist_medium_m=float(section.get("dist_medium_m", 15.0)),
            dist_low_m=float(section.get("dist_low_m", 20.0)),
            closing_threshold_mps=float(
                section.get("closing_threshold_mps", 0.15)),
        )

    def get_warning_engine_config(self) -> WarningEngineConfig:
        """Constructs a validated WarningEngineConfig dataclass instance."""
        section = self._raw_config.get("warning_engine", {})
        return WarningEngineConfig(
            min_activation_frames=int(section.get("min_activation_frames", 2)),
            min_deescalation_frames=int(
                section.get("min_deescalation_frames", 2)),
            hold_duration_sec=float(section.get("hold_duration_sec", 0.50)),
            enable_audio_alerts=bool(section.get("enable_audio_alerts", True)),
        )

    # -----------------------------------------------------------------
    # Runtime Override Helpers
    # -----------------------------------------------------------------

    def override_with_cli_args(self, args: Any) -> None:
        """
        Applies command-line argument overrides directly to internal config sections.
        """
        if getattr(args, "fps", None) is not None:
            self.camera["fps"] = float(args.fps)

        if getattr(args, "weights", None) is not None:
            self.detector["weights_path"] = str(args.weights)

        if getattr(args, "conf", None) is not None:
            self.detector["conf_threshold"] = float(args.conf)
