"""
Unit Test Suite for Warning Engine Subsystem (UC-10: Generating Collision Warning).

"""

from typing import Optional
import pytest

from src.core.dto import (
    CollisionRiskState,
    RiskLevel,
    WarningLevel
)
from src.warning.engine import RuleBaseWarningEngine, WarningEngineConfig


# =====================================================================
# Fixtures & Factory Helpers
# =====================================================================

@pytest.fixture
def default_config() -> WarningEngineConfig:
    """Provides a baseline engine configuration."""
    return WarningEngineConfig(
        min_activation_frames=2,
        min_deescalation_frames=2,
        hold_duration_sec=0.50,
        enable_audio_alerts=True,
    )


@pytest.fixture
def engine(default_config: WarningEngineConfig) -> RuleBaseWarningEngine:
    """Provides an initialized RuleBaseWarningEngine instance."""
    return RuleBaseWarningEngine(config=default_config)


def make_risk_state(
    risk_level: RiskLevel,
    timestamp: float,
    track_id: Optional[int] = 1,
    is_valid: bool = True,
    distance_z: Optional[float] = 15.0,
    v_rel: Optional[float] = -3.0,
    ttc: Optional[float] = 5.0,
) -> CollisionRiskState:

    return CollisionRiskState(
        track_id=track_id if risk_level != RiskLevel.NONE else None,
        risk_level=risk_level,
        distance_z_m=distance_z if risk_level != RiskLevel.NONE else None,
        v_rel_mps=v_rel if risk_level != RiskLevel.NONE else None,
        ttc_seconds=ttc if risk_level != RiskLevel.NONE else None,
        timestamp=timestamp,
        is_valid=is_valid,
        error_reason=None if is_valid else "Corrupted Telemetry",
    )


# =====================================================================
# 1. Configuration & Validation Tests (UT-ENG-01 to UT-ENG-06)
# =====================================================================

class TestWarningEngineConfigValidation:
    """Verifies schema validation and parameter bounds for WarningEngineConfig."""

    def test_ut_eng_01_default_configuration_bounds(self):
        """UT-ENG-01: Verifies default parameters satisfy calibrated physical and numerical ranges."""
        cfg = WarningEngineConfig()
        assert cfg.min_activation_frames == 2
        assert cfg.min_deescalation_frames == 2
        assert cfg.hold_duration_sec == 0.50
        assert cfg.enable_audio_alerts is True

    @pytest.mark.parametrize("invalid_frames", [0, -1, -5])
    def test_ut_eng_02_non_positive_frame_count_rejection(self, invalid_frames):
        """UT-ENG-02: Verifies non-positive activation and de-escalation frame thresholds raise ValueError."""
        with pytest.raises(ValueError, match="min_activation_frames must be >= 1"):
            WarningEngineConfig(min_activation_frames=invalid_frames)

        with pytest.raises(ValueError, match="min_deescalation_frames must be >= 1"):
            WarningEngineConfig(min_deescalation_frames=invalid_frames)

    @pytest.mark.parametrize("invalid_hold", [-0.01, -0.5, -2.0])
    def test_ut_eng_03_negative_hold_duration_rejection(self, invalid_hold):
        """UT-ENG-03: Verifies negative hold duration parameter values are rejected."""
        with pytest.raises(ValueError, match="hold_duration_sec must be >= 0.0"):
            WarningEngineConfig(hold_duration_sec=invalid_hold)

    def test_ut_eng_04_dataclass_instance_runtime_replacement(self, engine: RuleBaseWarningEngine):
        """UT-ENG-04: Verifies runtime configuration replacement via a validated dataclass instance."""
        new_cfg = WarningEngineConfig(
            min_activation_frames=3,
            min_deescalation_frames=3,
            hold_duration_sec=1.0,
            enable_audio_alerts=False,
        )
        engine.update_config(new_cfg)
        assert engine.config == new_cfg
        assert engine.config.min_activation_frames == 3
        assert engine.config.enable_audio_alerts is False

    def test_ut_eng_05_partial_dictionary_parameter_ingestion(self, engine: RuleBaseWarningEngine):
        """UT-ENG-05: Verifies selective parameter overrides via dictionary without altering unmentioned fields."""
        engine.update_config(
            {"min_activation_frames": 4, "hold_duration_sec": 0.80})
        assert engine.config.min_activation_frames == 4
        assert engine.config.hold_duration_sec == 0.80
        # Preserved defaults
        assert engine.config.min_deescalation_frames == 2
        assert engine.config.enable_audio_alerts is True

    def test_ut_eng_06_malformed_payload_rejection_and_transactional_rollback(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-06: Verifies rejection of unknown keys, invalid types, and invalid bounds without state corruption."""
        orig_cfg = engine.config

        # 1. Unknown Key
        with pytest.raises(KeyError, match="Unknown configuration parameter: 'unknown_key'"):
            engine.update_config({"unknown_key": 10})
        assert engine.config == orig_cfg

        # 2. Unsupported Type
        with pytest.raises(TypeError, match="Expected WarningEngineConfig or dict"):
            # type: ignore[arg-type]
            engine.update_config(["min_activation_frames", 3])
        assert engine.config == orig_cfg

        # 3. Invalid Value (Transactional Rollback)
        with pytest.raises(ValueError, match="min_activation_frames must be >= 1"):
            engine.update_config({"min_activation_frames": 0})
        assert engine.config == orig_cfg


# =====================================================================
# 2. Lifecycle, Diagnostic & Reset Tests (UT-ENG-07 to UT-ENG-09)
# =====================================================================

class TestWarningEngineLifecycleAndDiagnostics:
    """Verifies engine state reset and defensive error handling."""

    def test_ut_eng_07_engine_state_reset_functionality(self, engine: RuleBaseWarningEngine):
        """UT-ENG-07: Verifies reset() restores active warning level, track ID, hold timer, and counters."""
        # Drive engine to CRITICAL state
        engine.process_risk_state(make_risk_state(
            RiskLevel.HIGH, 100.0, track_id=4), 100.0)
        engine.process_risk_state(make_risk_state(
            RiskLevel.HIGH, 100.1, track_id=4), 100.1)
        assert engine.active_level == WarningLevel.CRITICAL
        assert engine.is_warning_active is True

        engine.reset()
        assert engine.active_level == WarningLevel.NONE
        assert engine.is_warning_active is False
        assert engine._active_track_id is None
        assert engine._hold_start_timestamp == 0.0
        assert all(count == 0 for count in engine._consecutive_hits.values())
        assert engine._consecutive_lower_hits == 0

    def test_ut_eng_08_invalid_risk_telemetry_handling(self, engine: RuleBaseWarningEngine):
        """UT-ENG-08: Verifies that corrupted or invalid kinematic states do not trigger alerts."""
        state = make_risk_state(RiskLevel.HIGH, 100.0,
                                track_id=5, is_valid=False)
        evt = engine.process_risk_state(state, 100.0)
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False
        assert engine.active_level == WarningLevel.NONE

    def test_ut_eng_09_nominal_roadway_risk_processing(self, engine: RuleBaseWarningEngine):
        """UT-ENG-09: Verifies nominal clear roadway risk produces inactive warning event."""
        state = make_risk_state(RiskLevel.NONE, 100.0,
                                track_id=None, is_valid=True)
        evt = engine.process_risk_state(state, 100.0)
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False
        assert evt.track_id is None


# =====================================================================
# 3. Escalation & Debounce Tests (UT-ENG-10 to UT-ENG-14)
# =====================================================================

class TestWarningEngineEscalation:
    """Verifies onset debouncing, cumulative persistence, and fast-track escalation."""

    def test_ut_eng_10_transient_single_frame_glitch_suppression(self, engine: RuleBaseWarningEngine):
        """UT-ENG-10: Verifies an isolated high-risk frame from baseline is suppressed by onset debounce."""
        state = make_risk_state(RiskLevel.HIGH, 100.0, track_id=2)
        evt = engine.process_risk_state(state, 100.0)
        assert evt.warning_level == WarningLevel.NONE
        assert evt.is_active is False
        assert engine.active_level == WarningLevel.NONE

    def test_ut_eng_11_stepwise_consecutive_onset_debouncing(self, engine: RuleBaseWarningEngine):
        """UT-ENG-11: Verifies that meeting the consecutive frame threshold engages corresponding warning."""
        # 1. Two consecutive LOW frames -> CAUTION
        evt1 = engine.process_risk_state(
            make_risk_state(RiskLevel.LOW, 100.0), 100.0)
        assert evt1.warning_level == WarningLevel.NONE
        evt2 = engine.process_risk_state(
            make_risk_state(RiskLevel.LOW, 100.1), 100.1)
        assert evt2.warning_level == WarningLevel.CAUTION
        assert evt2.is_active is True

        # 2. Transition towards MEDIUM -> requires 2 consecutive MEDIUM hits to escalate
        evt3 = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.2), 100.2)
        assert evt3.warning_level == WarningLevel.WARNING
        # Because continuity was already proven by CAUTION, fast-track will promote to MEDIUM on hit 1!
        # To test purely standard stepwise debouncing from baseline:
        engine.reset()
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 101.0), 101.0)
        assert engine.active_level == WarningLevel.NONE
        evt_med = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 101.1), 101.1)
        assert evt_med.warning_level == WarningLevel.WARNING
        assert evt_med.is_active is True

    def test_ut_eng_12_cumulative_multi_tier_persistence(self, engine: RuleBaseWarningEngine):
        """UT-ENG-12: Verifies higher-severity frames satisfy lower-tier persistence counters."""
        # Frame 1: HIGH (increments CAUTION, WARNING, CRITICAL to 1)
        evt1 = engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.0), 100.0)
        assert evt1.warning_level == WarningLevel.NONE

        # Frame 2: MEDIUM (increments CAUTION to 2, WARNING to 2, resets CRITICAL to 0)
        # Qualified level is WARNING because hits >= 2
        evt2 = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.1), 100.1)
        assert evt2.warning_level == WarningLevel.WARNING
        assert evt2.is_active is True

    def test_ut_eng_13_fast_track_escalation_on_established_threat(self, engine: RuleBaseWarningEngine):
        """UT-ENG-13: Verifies immediate escalation to peak threat when threat continuity is established."""
        # Frame 1: Threat tracking begins (MEDIUM -> hits: CAUT=1, WARN=1)
        evt1 = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.0), 100.0)
        assert evt1.warning_level == WarningLevel.NONE

        # Frame 2: Threat escalates (HIGH -> hits: CAUT=2, WARN=2, CRIT=1)
        # Base qualified rank is 2 (WARNING meets >= 2).
        # Fast-track rule promotes immediately to peak threat (CRITICAL with hits=1).
        evt2 = engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1), 100.1)
        assert evt2.warning_level == WarningLevel.CRITICAL
        assert evt2.is_active is True

    def test_ut_eng_14_direct_baseline_escalation_to_critical(self, engine: RuleBaseWarningEngine):
        """UT-ENG-14: Verifies two consecutive HIGH risk frames engage CRITICAL directly from baseline."""
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.0), 100.0)
        assert engine.active_level == WarningLevel.NONE

        evt = engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1), 100.1)
        assert evt.warning_level == WarningLevel.CRITICAL
        assert evt.is_active is True


# =====================================================================
# 4. Sustained Alerts, De-escalation & Hysteresis (UT-ENG-15 to UT-ENG-20)
# =====================================================================

class TestWarningEngineDeescalationAndHysteresis:
    """Verifies anti-chattering hold durations, consistent step-down, and track continuity."""

    def test_ut_eng_15_active_severity_self_loop_and_hold_anchor_refresh(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-15: Verifies sustained risk maintains active alert and advances the hold timer anchor."""
        # Engage WARNING
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.0), 100.0)
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.1), 100.1)
        assert engine.active_level == WarningLevel.WARNING
        assert engine._hold_start_timestamp == 100.1

        # Sustained MEDIUM at 100.2s and 100.3s
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.2), 100.2)
        assert engine._hold_start_timestamp == 100.2
        evt = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.3), 100.3)
        assert evt.warning_level == WarningLevel.WARNING
        assert engine._hold_start_timestamp == 100.3

    def test_ut_eng_16_anti_chattering_single_frame_lower_threat_latch(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-16: Verifies a single-frame drop in severity is latched by active hold hysteresis."""
        # Engage CRITICAL
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.0), 100.0)
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1), 100.1)
        assert engine.active_level == WarningLevel.CRITICAL

        # Single frame drop to MEDIUM (lower hit count = 1 < min_deescalation_frames)
        evt = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.2), 100.2)
        assert evt.warning_level == WarningLevel.CRITICAL
        assert engine.active_level == WarningLevel.CRITICAL
        assert engine._consecutive_lower_hits == 1

    def test_ut_eng_17_consistent_step_down_between_active_tiers(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-17: Verifies consecutive lower-threat frames step down the active warning"""
        # Engage CRITICAL at 100.1s
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.0), 100.0)
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1), 100.1)
        assert engine.active_level == WarningLevel.CRITICAL

        # Frame 1 of lower risk (MEDIUM) -> latched at CRITICAL
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.2), 100.2)
        assert engine.active_level == WarningLevel.CRITICAL

        # Frame 2 of lower risk (MEDIUM) -> consistent lower active threat met (2 frames)
        # Elapsed time is 0.2s (< 0.50s hold), but consistent step-down immediately triggers WARNING
        evt = engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.3), 100.3)
        assert evt.warning_level == WarningLevel.WARNING
        assert engine.active_level == WarningLevel.WARNING
        assert engine._hold_start_timestamp == 100.3

    def test_ut_eng_18_direct_step_down_from_critical_to_caution(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-18: Verifies active alert steps down directly from CRITICAL to CAUTION on consistent low risk."""
        # Engage CRITICAL
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.0), 100.0)
        engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1), 100.1)
        assert engine.active_level == WarningLevel.CRITICAL

        # 2 consecutive frames of LOW risk
        engine.process_risk_state(make_risk_state(RiskLevel.LOW, 100.2), 100.2)
        evt = engine.process_risk_state(
            make_risk_state(RiskLevel.LOW, 100.3), 100.3)
        assert evt.warning_level == WarningLevel.CAUTION
        assert engine.active_level == WarningLevel.CAUTION

    def test_ut_eng_19_dropout_protection_to_none_via_hold_timer_expiry(
        self, engine: RuleBaseWarningEngine
    ):
        """UT-ENG-19: Verifies active alerts clearing to NONE are latched until hold_duration_sec fully elapses."""
        # Engage WARNING at 100.1s (hold anchor = 100.1s, hold_duration = 0.50s -> expires at 100.6s)
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.0), 100.0)
        engine.process_risk_state(
            make_risk_state(RiskLevel.MEDIUM, 100.1), 100.1)
        assert engine.active_level == WarningLevel.WARNING

        # Target drops to NONE at 100.2s (elapsed 0.10s < 0.50s) -> Held
        evt1 = engine.process_risk_state(
            make_risk_state(RiskLevel.NONE, 100.2), 100.2)
        assert evt1.warning_level == WarningLevel.WARNING
        assert evt1.is_active is True

        # Target still NONE at 100.5s (elapsed 0.40s < 0.50s) -> Held
        evt2 = engine.process_risk_state(
            make_risk_state(RiskLevel.NONE, 100.5), 100.5)
        assert evt2.warning_level == WarningLevel.WARNING
        assert evt2.is_active is True

        # Target still NONE at 100.6s (elapsed 0.50s >= 0.50s) -> Expired and cleared
        evt3 = engine.process_risk_state(
            make_risk_state(RiskLevel.NONE, 100.6), 100.6)
        assert evt3.warning_level == WarningLevel.NONE
        assert evt3.is_active is False
        assert engine.active_level == WarningLevel.NONE

    def test_ut_eng_20_track_association_continuity_across_lifecycle(
        self, engine: RuleBaseWarningEngine
    ):
        """ UT-ENG-20: Verifies lead vehicle track ID is latched and cleared only upon return to NONE. """
        # Engage CRITICAL on Track ID 7
        engine.process_risk_state(make_risk_state(
            RiskLevel.HIGH, 100.0, track_id=7), 100.0)
        evt_active = engine.process_risk_state(
            make_risk_state(RiskLevel.HIGH, 100.1, track_id=7), 100.1)
        assert evt_active.warning_level == WarningLevel.CRITICAL
        assert evt_active.track_id == 7

        # Threat drops to NONE with track_id=None; alert is latched in hold window
        evt_held = engine.process_risk_state(make_risk_state(
            RiskLevel.NONE, 100.3, track_id=None), 100.3)
        assert evt_held.warning_level == WarningLevel.CRITICAL
        assert evt_held.track_id == 7  # Active track ID preserved during hold

        # Hold expires at 100.7s (elapsed 0.6s >= 0.5s)
        evt_cleared = engine.process_risk_state(
            make_risk_state(RiskLevel.NONE, 100.7, track_id=None), 100.7)
        assert evt_cleared.warning_level == WarningLevel.NONE
        assert evt_cleared.track_id is None
        assert engine._active_track_id is None
