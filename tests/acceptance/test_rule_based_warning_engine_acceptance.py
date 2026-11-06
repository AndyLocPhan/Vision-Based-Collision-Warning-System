"""
Acceptance Test Suite for UC-10: Generate Collision Warning.

"""

from typing import Optional
import pytest

from src.core.dto import CollisionRiskState, RiskLevel, WarningEvent, WarningLevel
from src.warning.engine import RuleBaseWarningEngine, WarningEngineConfig


# =====================================================================
# Fixtures & Helper Factories
# =====================================================================

def make_risk_state(
    track_id: Optional[int] = 1,
    risk_level: RiskLevel = RiskLevel.LOW,
    distance_z: Optional[float] = 18.0,
    v_rel: Optional[float] = -2.0,
    ttc: Optional[float] = 6.0,
    timestamp: float = 100.0,
    is_valid: bool = True,
    error_reason: Optional[str] = None,
) -> CollisionRiskState:
    """Helper factory for instantiating CollisionRiskState DTOs."""
    return CollisionRiskState(
        track_id=track_id,
        risk_level=risk_level,
        distance_z_m=distance_z,
        v_rel_mps=v_rel,
        ttc_seconds=ttc,
        timestamp=timestamp,
        is_valid=is_valid,
        error_reason=error_reason,
    )


@pytest.fixture
def engine() -> RuleBaseWarningEngine:
    """Provides a fresh RuleBaseWarningEngine configured with calibrated defaults."""
    return RuleBaseWarningEngine(
        WarningEngineConfig(
            min_activation_frames=2,
            min_deescalation_frames=2,
            hold_duration_sec=0.50,
            enable_audio_alerts=True,
        )
    )


# =====================================================================
# 1. Main Flow: Multi-Tier Escalation & Driver Notification
# =====================================================================

class TestWarningEngineMainFlow:
    """Validates nominal alert escalation, debouncing, fast-tracking, and HUD dispatch."""

    def test_at_war_01_multitier_escalation_with_debouncing(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-01: Main Flow.
        Validates that alert escalation requires 2 consecutive frames of threat confirmation.
        """
        # Frame 1: LOW threat arrives (hit 1 of 2) -> debouncing suppresses alert
        r1 = make_risk_state(risk_level=RiskLevel.LOW, timestamp=100.0)
        e1 = engine.process_risk_state(r1, 100.0)
        assert e1.warning_level == WarningLevel.NONE
        assert e1.is_active is False

        # Frame 2: LOW threat confirmed (hit 2 of 2) -> CAUTION activates
        r2 = make_risk_state(risk_level=RiskLevel.LOW, timestamp=100.1)
        e2 = engine.process_risk_state(r2, 100.1)
        assert e2.warning_level == WarningLevel.CAUTION
        assert e2.is_active is True
        assert engine.active_level == WarningLevel.CAUTION

    def test_at_war_02_emergency_fast_track_escalation(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-02: Main Flow.
        Validates immediate escalation to Critical without delay when threat continuity is established.
        """
        # Establish threat continuity at CAUTION (2 consecutive LOW frames)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.LOW, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.LOW, timestamp=100.1), 100.1)
        assert engine.active_level == WarningLevel.CAUTION

        # Sudden severe braking: Ingest HIGH threat on Frame 3
        r3 = make_risk_state(risk_level=RiskLevel.HIGH, timestamp=100.2)
        e3 = engine.process_risk_state(r3, 100.2)

        # Fast-track rule promotes immediately to CRITICAL to save driver reaction time
        assert e3.warning_level == WarningLevel.CRITICAL
        assert e3.is_active is True
        assert engine.active_level == WarningLevel.CRITICAL

    def test_at_war_03_sustained_alert_and_hold_timer_renewal(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-03: Main Flow.
        Validates that alert severity is maintained and hold timer renewed while threat persists.
        """
        # Engage WARNING (2 hits MEDIUM)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.MEDIUM, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.MEDIUM, timestamp=100.1), 100.1)
        assert engine.active_level == WarningLevel.WARNING

        # Threat persists at MEDIUM on frame 3 (t = 100.3 s)
        r3 = make_risk_state(risk_level=RiskLevel.MEDIUM, timestamp=100.3)
        e3 = engine.process_risk_state(r3, 100.3)

        assert e3.warning_level == WarningLevel.WARNING
        assert e3.is_active is True
        # Hold start timestamp must renew to the latest confirmed frame
        assert engine._hold_start_timestamp == 100.3

    def test_at_war_12_synchronous_warning_event_payload_structure(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-12: Main Flow.
        Validates that the emitted WarningEvent contains complete structured telemetry.
        """
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.HIGH, timestamp=100.0), 100.0)
        r2 = make_risk_state(
            track_id=7,
            risk_level=RiskLevel.HIGH,
            distance_z=8.5,
            v_rel=-4.0,
            ttc=2.1,
            timestamp=100.1,
        )
        e2 = engine.process_risk_state(r2, 100.1)

        assert isinstance(e2, WarningEvent)
        assert e2.timestamp == 100.1
        assert e2.track_id == 7
        assert e2.warning_level == WarningLevel.CRITICAL
        assert e2.is_active is True
        assert e2.source_risk == RiskLevel.HIGH
        assert e2.distance_z_m == 8.5
        assert e2.ttc_seconds == 2.1


# =====================================================================
# 2. Alternative & Exception Flows: Anti-Chattering, Step-Down & Fallbacks
# =====================================================================

class TestWarningEngineAlternativeFlows:
    """Validates hold duration latching, step-downs, glitch suppression, and dropouts."""

    def test_at_war_04_minimum_hold_duration_and_clearance(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-04: Flow A1.
        Validates that alert latches for 0.50 s after hazard clears before returning to NONE.
        """
        # Activate CAUTION at t = 100.1 s
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.LOW, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.LOW, timestamp=100.1), 100.1)
        assert engine.active_level == WarningLevel.CAUTION

        # Road clears (risk drops to NONE)
        r_clear = make_risk_state(
            track_id=None, risk_level=RiskLevel.NONE, timestamp=100.2)

        # At t = 100.2 s (elapsed 0.10 s < 0.50 s hold): Latched active
        e_hold1 = engine.process_risk_state(r_clear, 100.2)
        assert e_hold1.warning_level == WarningLevel.CAUTION
        assert e_hold1.is_active is True
        assert e_hold1.track_id == 1  # Latched to original hazard track

        # At t = 100.5 s (elapsed 0.40 s < 0.50 s hold): Still latched
        e_hold2 = engine.process_risk_state(r_clear, 100.5)
        assert e_hold2.warning_level == WarningLevel.CAUTION
        assert e_hold2.is_active is True

        # At t = 100.6 s (elapsed 0.50 s >= 0.50 s hold): Hold expires -> Clears to NONE
        e_expired = engine.process_risk_state(r_clear, 100.6)
        assert e_expired.warning_level == WarningLevel.NONE
        assert e_expired.is_active is False
        assert e_expired.track_id is None
        assert engine.active_level == WarningLevel.NONE

    def test_at_war_05_consistent_active_warning_stepdown(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-05: Flow A2.
        Validates that alert steps down after 2 consecutive lower active threat frames.
        """
        # Activate CRITICAL (2 frames HIGH)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.HIGH, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.HIGH, timestamp=100.1), 100.1)
        assert engine.active_level == WarningLevel.CRITICAL

        # Threat eases to MEDIUM on Frame 1 -> held at CRITICAL (step-down debounce 1/2)
        r_med1 = make_risk_state(risk_level=RiskLevel.MEDIUM, timestamp=100.2)
        e1 = engine.process_risk_state(r_med1, 100.2)
        assert e1.warning_level == WarningLevel.CRITICAL

        # Threat eases to MEDIUM on Frame 2 -> 2 consecutive lower hits satisfied -> steps down to WARNING
        r_med2 = make_risk_state(risk_level=RiskLevel.MEDIUM, timestamp=100.3)
        e2 = engine.process_risk_state(r_med2, 100.3)
        assert e2.warning_level == WarningLevel.WARNING
        assert e2.is_active is True
        assert engine.active_level == WarningLevel.WARNING

    def test_at_war_06_single_frame_transient_glitch_rejection(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-06: Flow A3.
        Validates that an isolated 1-frame risk spike does not trigger a false alert.
        """
        # Frame 1: Transient optical spike reports HIGH risk
        r_glitch = make_risk_state(risk_level=RiskLevel.HIGH, timestamp=100.0)
        e1 = engine.process_risk_state(r_glitch, 100.0)
        assert e1.warning_level == WarningLevel.NONE

        # Frame 2: Telemetry returns to NONE
        r_normal = make_risk_state(risk_level=RiskLevel.NONE, timestamp=100.1)
        e2 = engine.process_risk_state(r_normal, 100.1)
        assert e2.warning_level == WarningLevel.NONE
        assert engine.is_warning_active is False

    def test_at_war_07_corrupted_telemetry_suppression_at_baseline(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-07: Flow A4.
        Validates that risk states flagged as invalid are suppressed from generating alerts.
        """
        corrupted_state = make_risk_state(
            risk_level=RiskLevel.HIGH,
            is_valid=False,
            error_reason="Hardware Synchronization Failure",
            timestamp=100.0,
        )
        e = engine.process_risk_state(corrupted_state, 100.0)
        assert e.warning_level == WarningLevel.NONE
        assert e.is_active is False
        assert engine.is_warning_active is False

    def test_at_war_08_sensor_dropout_protection_during_active_alert(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-08: Flow A5.
        Validates that active warnings remain latched across sensor dropouts until hold expires.
        """
        # Activate WARNING
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.MEDIUM, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.MEDIUM, timestamp=100.1), 100.1)
        assert engine.active_level == WarningLevel.WARNING

        # Sensor drops out at t = 100.2 s (is_valid = False)
        r_dropout = make_risk_state(
            track_id=1, risk_level=RiskLevel.NONE, is_valid=False, timestamp=100.2)
        e_hold = engine.process_risk_state(r_dropout, 100.2)
        assert e_hold.warning_level == WarningLevel.WARNING
        assert e_hold.is_active is True

        # When 0.50 s hold duration expires at t = 100.6 s, clears safely
        e_clear = engine.process_risk_state(r_dropout, 100.6)
        assert e_clear.warning_level == WarningLevel.NONE
        assert e_clear.is_active is False


# =====================================================================
# 3. Edge Cases: Track Handover, Configuration & Reset
# =====================================================================

class TestWarningEngineEdgeCases:
    """Validates track association continuity, configuration parameter bounds, and state reset."""

    def test_at_war_09_target_vehicle_handover_continuity(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-09: Main Flow.
        Validates that track association transfers cleanly to a new target during an active alert.
        """
        # Active CRITICAL on Track 1
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.HIGH, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            track_id=1, risk_level=RiskLevel.HIGH, timestamp=100.1), 100.1)
        assert engine._active_track_id == 1

        # Track 2 becomes primary hazard with confirmed HIGH risk
        r_track2 = make_risk_state(
            track_id=2, risk_level=RiskLevel.HIGH, timestamp=100.2)
        e2 = engine.process_risk_state(r_track2, 100.2)

        assert e2.warning_level == WarningLevel.CRITICAL
        assert e2.track_id == 2
        assert engine._active_track_id == 2

    def test_at_war_10_runtime_configuration_validation_and_rollback(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-10: Flow A6.
        Validates parameter boundary checks and pristine rollback on illegal configuration values.
        """
        orig_config = engine.config

        # 1. Reject min_activation_frames < 1
        with pytest.raises(ValueError, match="min_activation_frames must be >= 1"):
            engine.update_config({"min_activation_frames": 0})

        # 2. Reject min_deescalation_frames < 1
        with pytest.raises(ValueError, match="min_deescalation_frames must be >= 1"):
            engine.update_config({"min_deescalation_frames": -1})

        # 3. Reject negative hold duration
        with pytest.raises(ValueError, match="hold_duration_sec must be >= 0.0"):
            engine.update_config({"hold_duration_sec": -0.2})

        # 4. Reject unrecognized parameter key
        with pytest.raises(KeyError, match="Unknown configuration parameter"):
            engine.update_config({"unknown_param": 100})

        # 5. Reject invalid object type
        with pytest.raises(TypeError, match="Expected WarningEngineConfig or dict"):
            engine.update_config(["invalid", "type"])

        # Verify pristine configuration retention
        assert engine.config == orig_config

    def test_at_war_11_engine_reset_to_clean_baseline(
        self, engine: RuleBaseWarningEngine
    ):
        """
        AT-WAR-11: Main Flow.
        Validates that reset() purges all active alerts, debounce counters, and associations.
        """
        # Engage WARNING
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.MEDIUM, timestamp=100.0), 100.0)
        engine.process_risk_state(make_risk_state(
            risk_level=RiskLevel.MEDIUM, timestamp=100.1), 100.1)
        assert engine.is_warning_active is True

        # Perform system reset
        engine.reset()

        assert engine.active_level == WarningLevel.NONE
        assert engine.is_warning_active is False
        assert engine._active_track_id is None
        assert engine._hold_start_timestamp == 0.0
        assert engine._consecutive_lower_hits == 0
        assert engine._consecutive_hits == {1: 0, 2: 0, 3: 0}
