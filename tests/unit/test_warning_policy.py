"""
Unit Test Suite for Warning Policy Subsystem.

Covers:
  - IWarningPolicy abstract interface contract (src/warning/warninng_interface.py)
  - TTC WarningPolicy (src/warning/ttc_policy.py)

"""

from typing import Any, Dict, Optional, Union
import pytest

from src.core.dto import CollisionRiskState, KinematicsData, RiskLevel
from src.warning.warning_interface import IWarningPolicy
from src.warning.ttc_policy import TtcDistanceWarningPolicy, TtcPolicyConfig


# =====================================================================
# Fixtures & Helpers
# =====================================================================

@pytest.fixture
def default_policy() -> TtcDistanceWarningPolicy:
    """Instantiates a policy using the default calibrated thresholds."""
    return TtcDistanceWarningPolicy()


def make_kinematics(
    track_id: int = 1,
    distance_z: Optional[float] = 30.0,
    v_rel: Optional[float] = -3.0,
    ttc: Optional[float] = 10.0,
    v_rel_x: Optional[float] = 0.0,
) -> KinematicsData:
    """KinematicsData instances."""
    return KinematicsData(
        track_id=track_id,
        distance_z=distance_z,
        v_rel=v_rel,
        ttc=ttc,
        v_rel_x=v_rel_x,
    )


# =====================================================================
# 1. Interface Integrity Tests (UT-POL-01 to UT-POL-03)
# =====================================================================

class TestIWarningPolicyInterface:
    """Verifies interface contract enforcement on IWarningPolicy."""

    def test_ut_pol_01_abstract_interface_direct_instantiation_guard(self):
        """UT-POL-01: Verifies direct instantiation of IWarningPolicy raises TypeError."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            IWarningPolicy()  # type: ignore[abstract]

    def test_ut_pol_02_incomplete_subclass_method_enforcement(self):
        """UT-POL-02: Verifies subclasses missing required abstract methods cannot be instantiated."""
        class IncompletePolicy(IWarningPolicy):
            def evaluate_risk(self, kinematics, timestamp):
                pass
            # Missing update_config and config property

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            IncompletePolicy()  # type: ignore[abstract]

    def test_ut_pol_03_concrete_polymorphic_contract_fulfillment(self):
        """UT-POL-03: Verifies any concrete implementation fulfilling the contract succeeds."""
        class DummyPolicy(IWarningPolicy):
            def __init__(self):
                self._cfg = {"mock_param": 1.0}

            def evaluate_risk(self, kinematics: Optional[KinematicsData], timestamp: float) -> CollisionRiskState:
                return CollisionRiskState(
                    track_id=getattr(kinematics, "track_id", None),
                    risk_level=RiskLevel.NONE,
                    distance_z_m=getattr(kinematics, "distance_z", None),
                    v_rel_mps=getattr(kinematics, "v_rel", None),
                    ttc_seconds=getattr(kinematics, "ttc", None),
                    timestamp=timestamp,
                    is_valid=True,
                )

            def update_config(self, config: Union[Any, Dict[str, Any]]) -> None:
                if isinstance(config, dict):
                    self._cfg.update(config)

            @property
            def config(self) -> Any:
                return self._cfg

        dummy = DummyPolicy()
        assert isinstance(dummy, IWarningPolicy)
        result = dummy.evaluate_risk(None, timestamp=10.0)
        assert result.risk_level == RiskLevel.NONE


# =====================================================================
# 2. Schema & Threshold Validation Tests (UT-POL-04 to UT-POL-07)
# =====================================================================

class TestTtcPolicyConfig:
    """Verifies threshold validation, physical bounds, and monotonicity."""

    def test_ut_pol_04_default_configuration_bounds_and_ordering(self):
        """UT-POL-04: Confirms default thresholds meet all monotonicity requirements."""
        cfg = TtcPolicyConfig()
        assert cfg.ttc_high_s == 5.0
        assert cfg.ttc_medium_s == 7.0
        assert cfg.ttc_low_s == 10.0
        assert cfg.dist_high_m == 10.0
        assert cfg.dist_medium_m == 15.0
        assert cfg.dist_low_m == 20.0
        assert cfg.closing_threshold_mps == 0.15

    @pytest.mark.parametrize(
        "ttc_high, ttc_med, ttc_low",
        [
            (0.0, 7.0, 10.0),    # Non-positive high threshold
            (-1.0, 7.0, 10.0),   # Negative high threshold
            (7.0, 7.0, 10.0),    # high == medium
            (8.0, 7.0, 10.0),    # high > medium
            (5.0, 10.0, 10.0),   # medium == low
            (5.0, 11.0, 10.0),   # medium > low
        ],
    )
    def test_ut_pol_05_ttc_threshold_monotonicity_validation(self, ttc_high, ttc_med, ttc_low):
        """UT-POL-05: Rejects non-monotonic or non-positive TTC boundaries."""
        with pytest.raises(ValueError, match="TTC thresholds must satisfy 0 < high < medium < low"):
            TtcPolicyConfig(ttc_high_s=ttc_high,
                            ttc_medium_s=ttc_med, ttc_low_s=ttc_low)

    @pytest.mark.parametrize(
        "dist_high, dist_med, dist_low",
        [
            (0.0, 15.0, 20.0),   # Non-positive high threshold
            (-5.0, 15.0, 20.0),  # Negative dist_high
            (15.0, 15.0, 20.0),  # high == medium
            (16.0, 15.0, 20.0),  # high > medium
            (10.0, 20.0, 20.0),  # medium == low
            (10.0, 25.0, 20.0),  # medium > low
        ],
    )
    def test_ut_pol_06_distance_buffer_monotonicity_validation(self, dist_high, dist_med, dist_low):
        """UT-POL-06: Rejects non-monotonic or non-positive longitudinal distance boundaries."""
        with pytest.raises(ValueError, match="Distance thresholds must satisfy 0 < high < medium < low"):
            TtcPolicyConfig(dist_high_m=dist_high,
                            dist_medium_m=dist_med, dist_low_m=dist_low)

    @pytest.mark.parametrize("closing_mps", [0.0, -0.15, -1.0])
    def test_ut_pol_07_closing_velocity_threshold_validation(self, closing_mps):
        """UT-POL-07: Rejects zero or negative closing velocity thresholds."""
        with pytest.raises(ValueError, match="closing_threshold_mps must be positive"):
            TtcPolicyConfig(closing_threshold_mps=closing_mps)


# =====================================================================
# 3. Risk Evaluation Tests (UT-POL-08 to UT-POL-15)
# =====================================================================

class TestTtcDistanceWarningPolicyEvaluation:
    """Verifies all operational branches of evaluate_risk (UC-09)."""

    def test_ut_pol_08_clear_corridor_nominal_state(self, default_policy):
        """UT-POL-08: Safe handling when no CIPV target is present (kinematics=None)."""
        res = default_policy.evaluate_risk(kinematics=None, timestamp=100.0)
        assert res.risk_level == RiskLevel.NONE
        assert res.track_id is None
        assert res.is_valid is True
        assert res.distance_z_m is None
        assert res.ttc_seconds is None
        assert res.error_reason is None

    def test_ut_pol_09_missing_distance_telemetry_diagnostic_handling(self, default_policy):
        """UT-POL-09: Diagnostic fault propagation when distance_z is unpopulated."""
        kin = make_kinematics(track_id=5, distance_z=None,
                              v_rel=-4.0, ttc=None)
        res = default_policy.evaluate_risk(kin, timestamp=100.5)
        assert res.risk_level == RiskLevel.NONE
        assert res.track_id == 5
        assert res.is_valid is False
        assert "Missing metric distance telemetry" in str(res.error_reason)

    def test_ut_pol_10_high_risk_dynamic_ttc_breach(self, default_policy):
        """UT-POL-10: Dynamic hazard: Z=35m but closing fast with TTC=4.5s (<= 5.0s)."""
        kin = make_kinematics(distance_z=35.0, v_rel=-7.78, ttc=4.5)
        res = default_policy.evaluate_risk(kin, timestamp=101.0)
        assert res.risk_level == RiskLevel.HIGH
        assert res.is_valid is True

    def test_ut_pol_11_high_risk_distance_floor_breach(self, default_policy):
        """UT-POL-11: Static hazard: Stopped vehicle at Z=8.0m (<= 10.0m) with TTC=None."""
        kin = make_kinematics(distance_z=8.0, v_rel=0.0, ttc=None)
        res = default_policy.evaluate_risk(kin, timestamp=101.0)
        assert res.risk_level == RiskLevel.HIGH
        assert res.is_valid is True

    def test_ut_pol_12_high_risk_exact_boundary_clamping(self, default_policy):
        """UT-POL-12: Inclusive boundary test on exact limits: TTC=5.0s and Z=10.0m."""
        res_ttc = default_policy.evaluate_risk(
            make_kinematics(distance_z=25.0, v_rel=-5.0, ttc=5.0), timestamp=102.0
        )
        assert res_ttc.risk_level == RiskLevel.HIGH

        res_dist = default_policy.evaluate_risk(
            make_kinematics(distance_z=10.0, v_rel=0.0, ttc=None), timestamp=102.0
        )
        assert res_dist.risk_level == RiskLevel.HIGH

    def test_ut_pol_13_medium_risk_multi_criteria_evaluation_and_boundaries(self, default_policy):
        """UT-POL-13: Medium risk evaluation via TTC in (5.0, 7.0] or Z in (10.0, 15.0]."""
        # TTC triggered
        res_ttc = default_policy.evaluate_risk(
            make_kinematics(distance_z=25.0, v_rel=-4.03, ttc=6.2), timestamp=103.0
        )
        assert res_ttc.risk_level == RiskLevel.MEDIUM

        # Distance triggered
        res_dist = default_policy.evaluate_risk(
            make_kinematics(distance_z=13.5, v_rel=0.0, ttc=None), timestamp=103.0
        )
        assert res_dist.risk_level == RiskLevel.MEDIUM

        # Exact boundary clamping
        res_ttc_bound = default_policy.evaluate_risk(
            make_kinematics(distance_z=30.0, v_rel=-4.28, ttc=7.0), timestamp=104.0
        )
        assert res_ttc_bound.risk_level == RiskLevel.MEDIUM

        res_dist_bound = default_policy.evaluate_risk(
            make_kinematics(distance_z=15.0, v_rel=0.0, ttc=None), timestamp=104.0
        )
        assert res_dist_bound.risk_level == RiskLevel.MEDIUM

    def test_ut_pol_14_low_risk_multi_criteria_evaluation_and_boundaries(self, default_policy):
        """UT-POL-14: Low risk evaluation via TTC in (7.0, 10.0] or Z in (15.0, 20.0]."""
        # TTC triggered
        res_ttc = default_policy.evaluate_risk(
            make_kinematics(distance_z=35.0, v_rel=-4.11, ttc=8.5), timestamp=105.0
        )
        assert res_ttc.risk_level == RiskLevel.LOW

        # Distance triggered
        res_dist = default_policy.evaluate_risk(
            make_kinematics(distance_z=18.0, v_rel=0.0, ttc=None), timestamp=105.0
        )
        assert res_dist.risk_level == RiskLevel.LOW

        # Exact boundary clamping
        res_ttc_bound = default_policy.evaluate_risk(
            make_kinematics(distance_z=40.0, v_rel=-4.0, ttc=10.0), timestamp=106.0
        )
        assert res_ttc_bound.risk_level == RiskLevel.LOW

        res_dist_bound = default_policy.evaluate_risk(
            make_kinematics(distance_z=20.0, v_rel=0.0, ttc=None), timestamp=106.0
        )
        assert res_dist_bound.risk_level == RiskLevel.LOW

    def test_ut_pol_15_nominal_headway_and_opening_trajectory_suppression(self, default_policy):
        """UT-POL-15: Risk suppression to NONE when beyond hazard bounds or opening headway."""
        # Distant target
        res_far = default_policy.evaluate_risk(
            make_kinematics(distance_z=45.0, v_rel=-3.91, ttc=11.5), timestamp=107.0
        )
        assert res_far.risk_level == RiskLevel.NONE

        # Opening headway
        res_open = default_policy.evaluate_risk(
            make_kinematics(distance_z=28.0, v_rel=+2.5, ttc=None), timestamp=107.0
        )
        assert res_open.risk_level == RiskLevel.NONE


# =====================================================================
# 4. Dynamic Configuration Tests (UT-POL-16 to UT-POL-19)
# =====================================================================

class TestTtcDistanceWarningPolicyConfigUpdates:
    """Verifies update_config supports dynamic overrides and defends against invalid state."""

    def test_ut_pol_16_full_configuration_dataclass_runtime_override(self, default_policy):
        """UT-POL-16: Verifies replacing configuration using a valid TtcPolicyConfig instance."""
        new_cfg = TtcPolicyConfig(
            ttc_high_s=3.0,
            ttc_medium_s=6.0,
            ttc_low_s=9.0,
            dist_high_m=8.0,
            dist_medium_m=12.0,
            dist_low_m=18.0,
        )
        default_policy.update_config(new_cfg)
        assert default_policy.config == new_cfg

        # TTC = 4.5s was previously HIGH (<= 5.0s), now evaluates to MEDIUM (<= 6.0s)
        kin = make_kinematics(distance_z=30.0, v_rel=-6.67, ttc=4.5)
        res = default_policy.evaluate_risk(kin, timestamp=110.0)
        assert res.risk_level == RiskLevel.MEDIUM

    def test_ut_pol_17_partial_dictionary_runtime_parameter_ingestion(self, default_policy):
        """UT-POL-17: Verifies runtime dictionary updates override target fields while preserving defaults."""
        default_policy.update_config({"ttc_high_s": 4.0, "dist_high_m": 8.0})
        assert default_policy.config.ttc_high_s == 4.0
        assert default_policy.config.dist_high_m == 8.0
        # Preserved defaults
        assert default_policy.config.ttc_medium_s == 7.0
        assert default_policy.config.dist_medium_m == 15.0

    def test_ut_pol_18_malformed_and_unknown_configuration_payload_rejection(self, default_policy):
        """UT-POL-18: Verifies supplying nonexistent keys raises KeyError and wrong types raise TypeError."""
        orig_cfg = default_policy.config
        with pytest.raises(KeyError, match="Unknown configuration parameter: 'invalid_key'"):
            default_policy.update_config({"invalid_key": 10.0})
        assert default_policy.config == orig_cfg

        with pytest.raises(TypeError, match="Expected TtcPolicyConfig or dict"):
            default_policy.update_config(
                ["ttc_high_s", 2.0])  # type: ignore[arg-type]
        assert default_policy.config == orig_cfg

    def test_ut_pol_19_transactional_reversion_on_invalid_dynamic_updates(self, default_policy):
        """UT-POL-19: Verifies invalid threshold updates raise ValueError and retain prior config."""
        orig_high = default_policy.config.ttc_high_s
        with pytest.raises(ValueError, match="TTC thresholds must satisfy"):
            # Setting ttc_high_s >= ttc_medium_s (7.0)
            default_policy.update_config({"ttc_high_s": 8.5})

        # Previous state preserved
        assert default_policy.config.ttc_high_s == orig_high
