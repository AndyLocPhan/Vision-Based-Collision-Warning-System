"""
TTC & Longitudinal Distance Forward Collision Warning Policy.

Implements a dual-criteria heuristic policy combining Time-to-Collision (TTC)
dynamics and absolute distance limits.
"""

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Union

from src.core.dto import CollisionRiskState, KinematicsData, RiskLevel
from src.warning.warning_interface import IWarningPolicy


@dataclass(frozen=True)
class TtcPolicyConfig:
    """
    Tunable threshold parameters for the TTC & Distance heuristic policy.

    """
    # Time-to-Collision thresholds (seconds) for closing headway
    ttc_high_s: float = 5.0
    ttc_medium_s: float = 7.0
    ttc_low_s: float = 10.0

    # Absolute longitudinal distance buffers (meters) for static/stopped hazards
    dist_high_m: float = 10.0
    dist_medium_m: float = 15.0
    dist_low_m: float = 20.0

    # Minimum closing velocity (m/s) required to trigger dynamic TTC evaluation
    closing_threshold_mps: float = 0.15

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforces threshold monotonicity and positive physical boundaries."""
        if not (0.0 < self.ttc_high_s < self.ttc_medium_s < self.ttc_low_s):
            raise ValueError(
                f"TTC thresholds must satisfy 0 < high < medium < low, "
                f"got ({self.ttc_high_s}, {self.ttc_medium_s}, {self.ttc_low_s})"
            )
        if not (0.0 < self.dist_high_m < self.dist_medium_m < self.dist_low_m):
            raise ValueError(
                f"Distance thresholds must satisfy 0 < high < medium < low, "
                f"got ({self.dist_high_m}, {self.dist_medium_m}, {self.dist_low_m})"
            )
        if self.closing_threshold_mps <= 0.0:
            raise ValueError(
                f"closing_threshold_mps must be positive, got {self.closing_threshold_mps}"
            )


class TtcDistanceWarningPolicy(IWarningPolicy):
    """
    Dual-criteria risk evaluation policy combining Time-to-Collision (TTC)
    dynamics and absolute longitudinal distance limits.
    """

    def __init__(self, config: Optional[TtcPolicyConfig] = None) -> None:
        self._config: TtcPolicyConfig = config or TtcPolicyConfig()

    @property
    def config(self) -> TtcPolicyConfig:
        return self._config

    def update_config(
        self,
        config: Union[TtcPolicyConfig, Dict[str, Any]],
    ) -> None:
        """
        Applies external parameter updates with strict validation.
        Supports full configuration replacement or partial dictionary overrides.
        """
        if isinstance(config, TtcPolicyConfig):
            config.validate()
            self._config = config
        elif isinstance(config, dict):
            updated_fields = {}
            for key, val in config.items():
                if hasattr(self._config, key):
                    updated_fields[key] = float(val)
                else:
                    raise KeyError(f"Unknown configuration parameter: '{key}'")

            new_config = replace(self._config, **updated_fields)
            new_config.validate()
            self._config = new_config
        else:
            raise TypeError(
                f"Expected TtcPolicyConfig or dict, got {type(config).__name__}"
            )

    def evaluate_risk(
        self,
        kinematics: Optional[KinematicsData],
        timestamp: float,
    ) -> CollisionRiskState:
        """
        Evaluates collision risk against configured TTC and distance thresholds (UC-09).
        """
        # Alternative Flow: Clear corridor (no CIPV detected)
        if kinematics is None:
            return CollisionRiskState(
                track_id=None,
                risk_level=RiskLevel.NONE,
                distance_z_m=None,
                v_rel_mps=None,
                ttc_seconds=None,
                timestamp=timestamp,
                is_valid=True,
                error_reason=None,
            )

        # Alternative Flow: Missing or corrupted distance telemetry
        if kinematics.distance_z is None:
            return CollisionRiskState(
                track_id=kinematics.track_id,
                risk_level=RiskLevel.NONE,
                distance_z_m=None,
                v_rel_mps=kinematics.v_rel,
                ttc_seconds=kinematics.ttc,
                timestamp=timestamp,
                is_valid=False,
                error_reason="Missing metric distance telemetry",
            )

        z_m = kinematics.distance_z
        ttc = kinematics.ttc
        v_rel = kinematics.v_rel

        # -----------------------------------------------------------------
        # 1. High Risk Criteria
        # -----------------------------------------------------------------
        is_high_ttc = ttc is not None and (ttc <= self._config.ttc_high_s)
        is_high_dist = z_m <= self._config.dist_high_m

        if is_high_ttc or is_high_dist:
            return CollisionRiskState(
                track_id=kinematics.track_id,
                risk_level=RiskLevel.HIGH,
                distance_z_m=z_m,
                v_rel_mps=v_rel,
                ttc_seconds=ttc,
                timestamp=timestamp,
                is_valid=True,
            )

        # -----------------------------------------------------------------
        # 2. Medium Risk Criteria
        # -----------------------------------------------------------------
        is_med_ttc = ttc is not None and (ttc <= self._config.ttc_medium_s)
        is_med_dist = z_m <= self._config.dist_medium_m

        if is_med_ttc or is_med_dist:
            return CollisionRiskState(
                track_id=kinematics.track_id,
                risk_level=RiskLevel.MEDIUM,
                distance_z_m=z_m,
                v_rel_mps=v_rel,
                ttc_seconds=ttc,
                timestamp=timestamp,
                is_valid=True,
            )

        # -----------------------------------------------------------------
        # 3. Low Risk Criteria
        # -----------------------------------------------------------------
        is_low_ttc = ttc is not None and (ttc <= self._config.ttc_low_s)
        is_low_dist = z_m <= self._config.dist_low_m

        if is_low_ttc or is_low_dist:
            return CollisionRiskState(
                track_id=kinematics.track_id,
                risk_level=RiskLevel.LOW,
                distance_z_m=z_m,
                v_rel_mps=v_rel,
                ttc_seconds=ttc,
                timestamp=timestamp,
                is_valid=True,
            )

        # -----------------------------------------------------------------
        # 4. Nominal Safe Headway
        # -----------------------------------------------------------------
        return CollisionRiskState(
            track_id=kinematics.track_id,
            risk_level=RiskLevel.NONE,
            distance_z_m=z_m,
            v_rel_mps=v_rel,
            ttc_seconds=ttc,
            timestamp=timestamp,
            is_valid=True,
        )
