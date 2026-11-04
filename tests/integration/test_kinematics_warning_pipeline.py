"""
Integration Test Suite for Kinematics-to-Warning Pipeline.

Tests Subsystem Flow:
  Spatial Coordinates -> KinematicsCalculator -> TtcDistanceWarningPolicy -> RuleBaseWarningEngine

"""

from typing import Any, List, Optional
import pytest

from src.core.dto import (
    CollisionRiskState,
    KinematicsData,
    RiskLevel,
    VehicleSpatialState,
    WarningEvent,
    WarningLevel,
)
from src.kinematics.kinematicsCalculator import KinematicsCalculator
from src.warning.engine import RuleBaseWarningEngine, WarningEngineConfig
from src.warning.ttc_policy import TtcDistanceWarningPolicy, TtcPolicyConfig


def make_spatial_state(
    track_id: int = 1,
    z_m: Optional[float] = 15.0,
    x_m: Optional[float] = 0.0,
    class_name: str = "car",
    box: Any = (100, 100, 200, 200),
    is_in_path: bool = True,
    is_cipv: bool = True,
) -> VehicleSpatialState:
    """instantiates VehicleSpatialState DTOs with perception defaults."""
    return VehicleSpatialState(
        track_id=track_id,
        class_name=class_name,
        box=box,
        x_m=x_m,
        z_m=z_m,
        is_in_path=is_in_path,
        is_cipv=is_cipv,
    )


class PipelineHarness:
    """Helper test fixture encapsulating the execution pipeline."""

    def __init__(
        self,
        kinematics: Optional[KinematicsCalculator] = None,
        policy: Optional[TtcDistanceWarningPolicy] = None,
        engine: Optional[RuleBaseWarningEngine] = None,
    ) -> None:
        self.kinematics = kinematics or KinematicsCalculator()
        self.policy = policy or TtcDistanceWarningPolicy()
        self.engine = engine or RuleBaseWarningEngine()

    def step(
        self,
        spatial_states: List[VehicleSpatialState],
        cipv: Optional[VehicleSpatialState],
        timestamp: float,
    ) -> tuple[Optional[KinematicsData], CollisionRiskState, WarningEvent]:
        """Executes a single end-to-end pipeline cycle."""
        self.kinematics.update_trajectories(spatial_states, timestamp)
        kin_data = self.kinematics.compute_kinematics(cipv, timestamp)
        risk_state = self.policy.evaluate_risk(kin_data, timestamp)
        warning_event = self.engine.process_risk_state(risk_state, timestamp)
        return kin_data, risk_state, warning_event


@pytest.fixture
def harness() -> PipelineHarness:
    """Provides an initialized pipeline harness."""
    return PipelineHarness(
        kinematics=KinematicsCalculator(
            window_size=6, min_samples=3, max_jump_m=2.5),
        policy=TtcDistanceWarningPolicy(TtcPolicyConfig()),
        engine=RuleBaseWarningEngine(
            WarningEngineConfig(
                min_activation_frames=2,
                min_deescalation_frames=2,
                hold_duration_sec=0.50,
            )
        ),
    )


# =====================================================================
# 1. Normal Pipeline Behaviors (IT-WAR-01 to IT-WAR-04)
# =====================================================================

class TestPipelineNormalBehaviors:
    """Verifies nominal approach, escalation, step-down, and dropout handling."""

    def test_it_war_01_progressive_approach_stepwise_escalation(self, harness: PipelineHarness):
        """IT-WAR-01: Verify progressive approach causes stepwise escalation to CAUTION and WARNING."""
        timeline = [
            (100.0, 20.4),
            (100.1, 20.2),
            (100.2, 20.0),
            (100.3, 19.8),
            (100.4, 14.8),
        ]

        events = []
        for t, z in timeline:
            state = make_spatial_state(track_id=1, x_m=0.0, z_m=z)
            _, risk, evt = harness.step([state], state, t)
            events.append((t, risk.risk_level, evt.warning_level))

        # Verification
        assert events[0][2] == WarningLevel.NONE
        assert events[1][2] == WarningLevel.NONE
        assert events[2][2] == WarningLevel.NONE     # Debounce 1/2
        assert events[3][2] == WarningLevel.CAUTION  # Debounce 2/2 -> CAUTION
        # Fast-track promotion on continuity
        assert events[4][2] == WarningLevel.WARNING

    def test_it_war_02_emergency_closing_fast_track_escalation(self, harness: PipelineHarness):
        """IT-WAR-02: Verify rapid closure triggers fast-track escalation directly to CRITICAL."""
        # Frame 1 & 2: Steady LOW threat establishes threat continuity
        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=18.0)
        harness.step([s1], s1, 100.0)

        s2 = make_spatial_state(track_id=1, x_m=0.0, z_m=17.5)
        _, risk2, evt2 = harness.step([s2], s2, 100.1)
        assert risk2.risk_level == RiskLevel.LOW
        # Continuity established (2 hits)
        assert evt2.warning_level == WarningLevel.CAUTION

        # Frame 3: Rapid closing event; vehicle enters HIGH risk threshold (Z=8m <= 10m)
        s3 = make_spatial_state(track_id=1, x_m=0.0, z_m=8.0)
        _, risk3, evt3 = harness.step([s3], s3, 100.2)
        assert risk3.risk_level == RiskLevel.HIGH
        # Fast-track rule promotes immediately to peak threat without an extra 2-frame delay
        assert evt3.warning_level == WarningLevel.CRITICAL
        assert evt3.is_active is True

    def test_it_war_03_consistent_step_down_deescalation(self, harness: PipelineHarness):
        """IT-WAR-03: Verify consistent lower threat steps down alert level"""
        # 1. Drive system to CRITICAL
        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=8.0)
        harness.step([s1], s1, 100.0)
        s2 = make_spatial_state(track_id=1, x_m=0.0, z_m=7.5)
        _, _, evt2 = harness.step([s2], s2, 100.1)
        assert evt2.warning_level == WarningLevel.CRITICAL

        # 2. Threat eases to MEDIUM (Z=14.0m)
        # Frame 1 at lower threat: held at CRITICAL (debounce 1/2)
        s3 = make_spatial_state(track_id=1, x_m=0.0, z_m=14.0)
        _, risk3, evt3 = harness.step([s3], s3, 100.2)
        assert risk3.risk_level == RiskLevel.MEDIUM
        assert evt3.warning_level == WarningLevel.CRITICAL

        # Frame 2 at lower threat: 2 consecutive frames -> steps down to WARNING (elapsed 0.2s < 0.5s hold)
        s4 = make_spatial_state(track_id=1, x_m=0.0, z_m=14.0)
        _, risk4, evt4 = harness.step([s4], s4, 100.3)
        assert risk4.risk_level == RiskLevel.MEDIUM
        assert evt4.warning_level == WarningLevel.WARNING
        assert evt4.is_active is True

    def test_it_war_04_lane_clearance_hold_timer_dropout(self, harness: PipelineHarness):
        """IT-WAR-04: Verify corridor clearance latches alert for 0.5s before clearing to NONE."""
        # Engage WARNING
        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=14.0)
        harness.step([s1], s1, 100.0)
        s2 = make_spatial_state(track_id=1, x_m=0.0, z_m=13.8)
        harness.step([s2], s2, 100.1)
        assert harness.engine.active_level == WarningLevel.WARNING

        # Vehicle changes lanes (clears corridor) -> cipv = None
        # t=100.2 (elapsed 0.1s < 0.5s) -> Held
        _, _, evt1 = harness.step([], None, 100.2)
        assert evt1.warning_level == WarningLevel.WARNING
        assert evt1.is_active is True
        assert evt1.track_id == 1  # Track ID latched during hold

        # t=100.5 (elapsed 0.4s < 0.5s) -> Held
        _, _, evt2 = harness.step([], None, 100.5)
        assert evt2.warning_level == WarningLevel.WARNING
        assert evt2.is_active is True

        # t=100.6 (elapsed 0.5s >= 0.5s) -> Hold expires, clears to NONE
        _, _, evt3 = harness.step([], None, 100.6)
        assert evt3.warning_level == WarningLevel.NONE
        assert evt3.is_active is False
        assert evt3.track_id is None

# =====================================================================
# 2. Fallbacks & Filtering (IT-WAR-05 to IT-WAR-08)
# =====================================================================


class TestPipelineFallbacksAndFiltering:
    """Verifies static distance fallbacks and optical depth outlier filtering."""

    def test_it_war_05_upstream_metric_distance_dropout(self, harness: PipelineHarness):
        """IT-WAR-05: Verify dropped depth measurement (z_m=None) propagates invalid risk and suppresses alerts."""
        corrupted_state = make_spatial_state(track_id=2, x_m=0.1, z_m=None)
        kin, risk, evt = harness.step(
            [corrupted_state], corrupted_state, 100.0)

        assert kin is not None
        assert kin.distance_z is None
        assert risk.is_valid is False
        assert risk.risk_level == RiskLevel.NONE
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False

    def test_it_war_06_null_cipv_telemetry(self, harness: PipelineHarness):
        """IT-WAR-06: Verify clear corridor (cipv=None) produces nominal safe output."""
        kin, risk, evt = harness.step([], None, 100.0)

        assert kin is None
        assert risk.is_valid is True
        assert risk.risk_level == RiskLevel.NONE
        assert risk.track_id is None
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False

    def test_it_war_07_insufficient_history_warmup_distance_fallback(
        self, harness: PipelineHarness
    ):
        """IT-WAR-07: Verify static distance threshold before velocity can be regressed."""
        # Obstacle suddenly detected close ahead at Z=9.0m (HIGH risk distance <= 10m)
        # Frames 1 and 2 have < 3 samples, so v_rel and ttc will be None
        s1 = make_spatial_state(track_id=5, x_m=0.0, z_m=9.0)
        kin1, risk1, evt1 = harness.step([s1], s1, 100.0)
        assert kin1.v_rel is None
        assert kin1.ttc is None
        assert risk1.risk_level == RiskLevel.HIGH  # Triggered by distance boundary
        assert evt1.warning_level == WarningLevel.NONE  # Debounce 1/2

        s2 = make_spatial_state(track_id=5, x_m=0.0, z_m=9.0)
        kin2, risk2, evt2 = harness.step([s2], s2, 100.1)
        assert kin2.v_rel is None
        assert risk2.risk_level == RiskLevel.HIGH
        assert evt2.warning_level == WarningLevel.CRITICAL  # Debounce 2/2 -> Engages!

    def test_it_war_08_optical_disparity_depth_spike_rejection(self, harness: PipelineHarness):
        """IT-WAR-08: Verify median outlier filter suppresses false optical depth spikes."""
        # Establish stable history at 25m (3 samples)
        for i, t in enumerate([100.0, 100.1, 100.2]):
            s = make_spatial_state(track_id=1, x_m=0.0, z_m=25.0)
            harness.step([s], s, t)

        # Ingest single-frame glitch: depth jumps abruptly to 5.0m (residual |5.0 - 25.0| = 20 > 2.5m)
        spike = make_spatial_state(track_id=1, x_m=0.0, z_m=5.0)
        kin_spike, risk_spike, evt_spike = harness.step([spike], spike, 100.3)

        # The spike is stripped by _filter_outliers; derivatives use valid historical points
        assert kin_spike.distance_z == 5.0  # Pass-through distance
        if kin_spike.v_rel is not None:
            assert kin_spike.v_rel >= -1.0
        # Single-frame depth jump suppressed by debounce
        assert evt_spike.warning_level == WarningLevel.NONE


# =====================================================================
# 3. Corner Cases & Dynamics (IT-WAR-09 to IT-WAR-12)
# =====================================================================

class TestPipelineCornerCases:
    """Verifies opening headways scenario."""

    def test_it_war_09_opening_headway_ttc_suppression(self, harness: PipelineHarness):
        """IT-WAR-09: Verify TTC is suppressed when lead vehicle is pulling away (v_rel > 0)."""
        # Vehicle accelerating away: 18.0m -> 18.5m -> 19.0m -> 19.5m (v_rel = +5.0 m/s)
        timeline = [(100.0, 18.0), (100.1, 18.5), (100.2, 19.0), (100.3, 19.5)]

        for t, z in timeline:
            s = make_spatial_state(track_id=1, x_m=0.0, z_m=z)
            kin, risk, evt = harness.step([s], s, t)

        assert kin.v_rel > 0.0
        assert kin.ttc is None  # TTC must be suppressed
        # Distance is 19.5m <= 20m, so risk is LOW (Caution), but never MEDIUM or HIGH
        assert risk.risk_level == RiskLevel.LOW
        assert evt.warning_level in (WarningLevel.NONE, WarningLevel.CAUTION)

    def test_it_war_10_target_vehicle_handover_and_history_eviction(
        self, harness: PipelineHarness
    ):
        """IT-WAR-10: Verify history is evicted and new track is initialized on CIPV handover."""
        # Track 1 active
        for t in [100.0, 100.1, 100.2]:
            s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=25.0)
            harness.step([s1], s1, t)
        assert 1 in harness.kinematics._history

        # Handover: Track 1 departs; Track 2 becomes CIPV at 12m closing at -2.5m/s
        s2 = make_spatial_state(track_id=2, x_m=0.0, z_m=12.0)
        _, risk_handover, evt_handover = harness.step([s2], s2, 100.3)

        # Track 1 must be evicted from trajectory buffer
        assert 1 not in harness.kinematics._history
        assert 2 in harness.kinematics._history
        # Track 2 evaluated without cross-contamination from Track 1
        assert risk_handover.track_id == 2
        assert risk_handover.risk_level == RiskLevel.MEDIUM  # Z=12m <= 15m

    def test_it_war_11_borderline_closing_velocity_threshold(self, harness: PipelineHarness):
        """IT-WAR-11: Verify TTC is gated off when closing velocity is below 0.15 m/s threshold."""
        # Vehicle closing at -0.10 m/s (slower than closing_thresh_mps = 0.15 m/s)
        timeline = [(100.0, 16.00), (100.1, 15.99), (100.2, 15.98)]
        for t, z in timeline:
            s = make_spatial_state(track_id=1, x_m=0.0, z_m=z)
            kin, risk, _ = harness.step([s], s, t)

        assert kin.v_rel is not None
        assert abs(kin.v_rel) < 0.15
        assert kin.ttc is None  # Gated off
        # Distance = 15.98m (> 15m Medium threshold, <= 20m Low threshold)
        assert risk.risk_level == RiskLevel.LOW

    def test_it_war_12_reescalation_during_active_hold_window(self, harness: PipelineHarness):
        """IT-WAR-12: Verify immediate re-escalation if danger intensifies while holding a warning."""
        # 1. Engage WARNING
        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=14.0)
        harness.step([s1], s1, 100.0)
        s2 = make_spatial_state(track_id=1, x_m=0.0, z_m=13.8)
        harness.step([s2], s2, 100.1)
        assert harness.engine.active_level == WarningLevel.WARNING

        # 2. Threat eases to LOW (18.0m <= 20.0m) for 1 frame (held at WARNING)
        s3 = make_spatial_state(track_id=1, x_m=0.0, z_m=18.0)
        _, risk3, evt3 = harness.step([s3], s3, 100.2)
        assert risk3.risk_level == RiskLevel.LOW
        assert evt3.warning_level == WarningLevel.WARNING

        # 3. Sudden braking event during hold window (Z=7.0m <= 10.0m -> HIGH)
        s4 = make_spatial_state(track_id=1, x_m=0.0, z_m=7.0)
        _, risk4, evt4 = harness.step([s4], s4, 100.3)
        assert risk4.risk_level == RiskLevel.HIGH
        # Threat continuity is intact (LOW >= 2 frames) -> fast-track immediately promotes to CRITICAL
        assert evt4.warning_level == WarningLevel.CRITICAL
        assert evt4.is_active is True

# =====================================================================
# 4. Error Handling & Contract Violations (IT-WAR-13 to IT-WAR-15)
# =====================================================================


class TestPipelineErrorHandling:
    """Verifies robustness against mathematical degeneracy, invalid config payloads, and corrupted telemetry."""

    def test_it_war_13_zero_denominator_telemetry_anomaly(self, harness: PipelineHarness):
        """IT-WAR-13: Verify mathematical degeneracy prevention in linear regression under frozen timestamps."""
        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=12.0)
        harness.step([s1], s1, 100.0)
        harness.step([s1], s1, 100.0)
        kin, risk, evt = harness.step([s1], s1, 100.0)

        assert kin is not None
        assert kin.v_rel is None
        assert kin.ttc is None
        assert risk.risk_level == RiskLevel.MEDIUM
        assert risk.is_valid is True

    def test_it_war_14_dynamic_pipeline_reconfiguration_rollback(self, harness: PipelineHarness):
        """IT-WAR-14: Verify runtime rejection of invalid parameters and defensive configuration rollback."""
        orig_policy_cfg = harness.policy.config
        orig_engine_cfg = harness.engine.config

        with pytest.raises(ValueError, match="TTC thresholds must satisfy"):
            harness.policy.update_config(
                {"ttc_high_s": 8.0, "ttc_medium_s": 6.0})

        with pytest.raises(ValueError, match="hold_duration_sec must be >= 0.0"):
            harness.engine.update_config({"hold_duration_sec": -0.5})

        with pytest.raises(KeyError, match="Unknown configuration parameter"):
            harness.engine.update_config({"unsupported_key": 10})

        assert harness.policy.config == orig_policy_cfg
        assert harness.engine.config == orig_engine_cfg

        s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=12.0)
        _, risk, _ = harness.step([s1], s1, 100.0)
        assert risk.risk_level == RiskLevel.MEDIUM

    def test_it_war_15_corrupted_upstream_telemetry_suppression(self, harness: PipelineHarness):
        """IT-WAR-15: Verify defensive handling and suppression when upstream flags telemetry corruption."""
        corrupt_state = CollisionRiskState(
            track_id=1,
            risk_level=RiskLevel.HIGH,
            distance_z_m=5.0,
            v_rel_mps=-5.0,
            ttc_seconds=1.0,
            timestamp=100.0,
            is_valid=False,
            error_reason="Hardware Synchronization Failure",
        )

        evt = harness.engine.process_risk_state(corrupt_state, 100.0)
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False
