"""
Acceptance Test Suite for UC-09: Determine Collision Risk.

"""

from typing import Optional
import pytest

from src.core.dto import KinematicsData, RiskLevel
from src.warning.ttc_policy import TtcDistanceWarningPolicy, TtcPolicyConfig


# =====================================================================
# Fixtures & Helper Factories
# =====================================================================

def make_kinematics(
    track_id: int = 1,
    distance_z: Optional[float] = 25.0,
    v_rel: Optional[float] = -3.0,
    ttc: Optional[float] = None,
    v_rel_x: Optional[float] = 0.0,
    timestamp: float = 100.0,
) -> KinematicsData:
    """Helper factory for instantiating KinematicsData DTOs."""
    return KinematicsData(
        track_id=track_id,
        distance_z=distance_z,
        v_rel=v_rel,
        ttc=ttc,
        v_rel_x=v_rel_x,
        timestamp=timestamp,
    )


@pytest.fixture
def policy() -> TtcDistanceWarningPolicy:
    """Provides a TtcDistanceWarningPolicy instance with default thresholds."""
    return TtcDistanceWarningPolicy(TtcPolicyConfig())


# =====================================================================
# 1. Main Flow: Dynamic Time-to-Collision Risk Evaluation
# =====================================================================

class TestDynamicTtcRiskEvaluation:
    """Validates risk classification driven by dynamic closing Time-to-Collision."""

    def test_at_rsk_01_dynamic_high_risk_via_critical_closing_ttc(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-01: Main Flow.
        Validates High Risk classification when TTC <= 5.0 s, even at a moderate distance (25m).
        """
        kin = make_kinematics(track_id=1, distance_z=25.0,
                              v_rel=-6.25, ttc=4.0)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.HIGH
        assert risk.is_valid is True
        assert risk.error_reason is None
        assert risk.distance_z_m == 25.0
        assert risk.ttc_seconds == 4.0

    def test_at_rsk_02_dynamic_medium_risk_via_warning_closing_ttc(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-02: Main Flow.
        Validates Medium Risk classification when 5.0 s < TTC <= 7.0 s at distance > 15m.
        """
        kin = make_kinematics(track_id=1, distance_z=25.0,
                              v_rel=-3.85, ttc=6.5)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.MEDIUM
        assert risk.is_valid is True
        assert risk.error_reason is None
        assert risk.ttc_seconds == 6.5

    def test_at_rsk_03_dynamic_low_risk_via_advisory_closing_ttc(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-03: Main Flow.
        Validates Low Risk classification when 7.0 s < TTC <= 10.0 s at distance > 20m.
        """
        kin = make_kinematics(track_id=1, distance_z=25.0,
                              v_rel=-2.77, ttc=9.0)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.LOW
        assert risk.is_valid is True
        assert risk.error_reason is None
        assert risk.ttc_seconds == 9.0


# =====================================================================
# 2. Main Flow: Static / Stopped Obstacle Proximity Evaluation
# =====================================================================

class TestStaticProximityRiskEvaluation:
    """Validates risk classification driven by distance buffers when TTC is unavailable."""

    def test_at_rsk_04_static_high_risk_via_critical_proximity_buffer(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-04: Main Flow.
        Validates High Risk classification when obstacle distance <= 10.0 m (TTC is None).
        """
        kin = make_kinematics(track_id=1, distance_z=8.0, v_rel=0.0, ttc=None)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.HIGH
        assert risk.is_valid is True
        assert risk.distance_z_m == 8.0
        assert risk.ttc_seconds is None

    def test_at_rsk_05_static_medium_risk_via_warning_proximity_buffer(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-05: Main Flow.
        Validates Medium Risk classification when 10.0 m < distance <= 15.0 m (TTC is None).
        """
        kin = make_kinematics(track_id=1, distance_z=13.0, v_rel=0.0, ttc=None)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.MEDIUM
        assert risk.is_valid is True
        assert risk.distance_z_m == 13.0

    def test_at_rsk_06_static_low_risk_via_advisory_proximity_buffer(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-06: Main Flow.
        Validates Low Risk classification when 15.0 m < distance <= 20.0 m (TTC is None).
        """
        kin = make_kinematics(track_id=1, distance_z=18.0, v_rel=0.0, ttc=None)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.LOW
        assert risk.is_valid is True
        assert risk.distance_z_m == 18.0

    def test_at_rsk_07_nominal_safe_headway_beyond_all_boundaries(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-07: Main Flow.
        Validates RiskLevel.NONE when distance > 20.0 m and closing TTC > 10.0 s.
        """
        kin = make_kinematics(track_id=1, distance_z=25.0,
                              v_rel=-2.0, ttc=11.5)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.NONE
        assert risk.is_valid is True
        assert risk.error_reason is None

    def test_at_rsk_08_opening_headway_non_closing_suppression(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-08: Main Flow.
        Validates that opening headway (v_rel > 0) with distance > 20.0 m evaluates to NONE.
        """
        kin = make_kinematics(track_id=1, distance_z=22.0, v_rel=3.0, ttc=None)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.NONE
        assert risk.is_valid is True
        assert risk.ttc_seconds is None


# =====================================================================
# 3. Alternative & Exception Flows: Diagnostics & Robustness
# =====================================================================

class TestRiskAlternativeAndExceptionFlows:
    """Validates missing telemetry handling, clear travel corridors, and configuration rollback."""

    def test_at_rsk_09_missing_metric_distance_telemetry(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-09: Flow A1.
        Validates unassessed invalid risk state reporting when distance is None.
        """
        kin = make_kinematics(track_id=2, distance_z=None,
                              v_rel=-2.0, ttc=None)
        risk = policy.evaluate_risk(kin, timestamp=100.0)

        assert risk.risk_level == RiskLevel.NONE
        assert risk.is_valid is False
        assert risk.error_reason == "Missing metric distance telemetry"
        assert risk.track_id == 2
        assert risk.distance_z_m is None

    def test_at_rsk_10_clear_roadway_corridor_handling(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-10: Flow A2.
        Validates nominal safe state reporting when no vehicle is in path (kinematics is None).
        """
        risk = policy.evaluate_risk(None, timestamp=100.0)

        assert risk.risk_level == RiskLevel.NONE
        assert risk.is_valid is True
        assert risk.track_id is None
        assert risk.distance_z_m is None
        assert risk.ttc_seconds is None
        assert risk.error_reason is None

    def test_at_rsk_11_rejection_of_non_monotonic_ttc_thresholds(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-11: Flow A3.
        Validates rejection of non-monotonic TTC thresholds (High >= Medium).
        """
        orig_config = policy.config

        with pytest.raises(ValueError, match="TTC thresholds must satisfy"):
            policy.update_config({"ttc_high_s": 8.0, "ttc_medium_s": 6.0})

        # Ensure state is preserved without partial updates
        assert policy.config == orig_config

    def test_at_rsk_12_rejection_of_non_monotonic_distance_thresholds(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-12: Flow A3.
        Validates rejection of non-monotonic distance thresholds (High >= Medium).
        """
        orig_config = policy.config

        with pytest.raises(ValueError, match="Distance thresholds must satisfy"):
            policy.update_config({"dist_high_m": 18.0, "dist_medium_m": 12.0})

        assert policy.config == orig_config

    def test_at_rsk_13_rejection_of_invalid_closing_speed_and_unknown_keys(
        self, policy: TtcDistanceWarningPolicy
    ):
        """
        AT-RSK-13: Flow A3.
        Validates rejection of non-positive closing thresholds and unrecognized keys.
        """
        orig_config = policy.config

        # 1. Non-positive closing speed threshold
        with pytest.raises(ValueError, match="closing_threshold_mps must be positive"):
            policy.update_config({"closing_threshold_mps": -0.1})

        # 2. Unknown configuration parameter
        with pytest.raises(KeyError, match="Unknown configuration parameter"):
            policy.update_config({"unsupported_parameter": 42.0})

        # 3. Invalid object type
        with pytest.raises(TypeError, match="Expected TtcPolicyConfig or dict"):
            policy.update_config(["invalid", "type"])

        # Verify pristine configuration retention
        assert policy.config == orig_config
