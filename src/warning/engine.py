"""
Forward Collision Warning Engine (UC-10: Generating Collision Warning).

"""

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Union

from src.core.dto import (
    CollisionRiskState,
    RiskLevel,
    WarningEvent,
    WarningLevel,
)


_RISK_TO_WARNING_MAP: Dict[RiskLevel, WarningLevel] = {
    RiskLevel.NONE: WarningLevel.NONE,
    RiskLevel.LOW: WarningLevel.CAUTION,
    RiskLevel.MEDIUM: WarningLevel.WARNING,
    RiskLevel.HIGH: WarningLevel.CRITICAL,
}

_WARNING_SEVERITY_RANK: Dict[WarningLevel, int] = {
    WarningLevel.NONE: 0,
    WarningLevel.CAUTION: 1,
    WarningLevel.WARNING: 2,
    WarningLevel.CRITICAL: 3,
}

_RANK_TO_WARNING_MAP: Dict[int, WarningLevel] = {
    0: WarningLevel.NONE,
    1: WarningLevel.CAUTION,
    2: WarningLevel.WARNING,
    3: WarningLevel.CRITICAL,
}


@dataclass(frozen=True)
class WarningEngineConfig:
    """
    Tunable lifecycle and filtering parameters for the warning engine.
    """
    # Consecutive frame persistence required to escalate alert level
    min_activation_frames: int = 2

    # Consecutive frame persistence required to de-escalate to a lower active warning
    min_deescalation_frames: int = 2

    # Minimum latching duration (seconds) before an active alert clears to NONE
    hold_duration_sec: float = 0.50

    # Global acoustic alert suppression toggle
    enable_audio_alerts: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Enforces operational parameter bounds."""
        if self.min_activation_frames < 1:
            raise ValueError(
                f"min_activation_frames must be >= 1, got {self.min_activation_frames}"
            )
        if self.min_deescalation_frames < 1:
            raise ValueError(
                f"min_deescalation_frames must be >= 1, got {self.min_deescalation_frames}"
            )
        if self.hold_duration_sec < 0.0:
            raise ValueError(
                f"hold_duration_sec must be >= 0.0, got {self.hold_duration_sec}"
            )


class RuleBaseWarningEngine:
    """
    Rule-based warning engine (UC-10).

    """

    def __init__(self, config: Optional[WarningEngineConfig] = None) -> None:
        self._config: WarningEngineConfig = config or WarningEngineConfig()

        # FSM Active State
        self._active_level: WarningLevel = WarningLevel.NONE
        self._active_track_id: Optional[int] = None
        self._hold_start_timestamp: float = 0.0

        # Hierarchical cumulative persistence counters: rank -> consecutive hit count
        self._consecutive_hits: Dict[int, int] = {1: 0, 2: 0, 3: 0}

        # Consecutive counter for consistent lower threat observation
        self._consecutive_lower_hits: int = 0

    @property
    def config(self) -> WarningEngineConfig:
        """Exposes active engine configuration."""
        return self._config

    @property
    def active_level(self) -> WarningLevel:
        """Current active warning level emitted by the FSM."""
        return self._active_level

    @property
    def is_warning_active(self) -> bool:
        """True if any driver alert (Caution, Warning, Critical) is currently firing."""
        return self._active_level != WarningLevel.NONE

    def update_config(
        self,
        config: Union[WarningEngineConfig, Dict[str, Any]],
    ) -> None:
        """
        Dynamically updates parameters with runtime validation.
        Supports full configuration replacement or partial dictionary overrides.
        """
        if isinstance(config, WarningEngineConfig):
            config.validate()
            self._config = config
        elif isinstance(config, dict):
            updated_fields = {}
            for key, val in config.items():
                if hasattr(self._config, key):
                    target_type = type(getattr(self._config, key))
                    updated_fields[key] = target_type(val)
                else:
                    raise KeyError(f"Unknown configuration parameter: '{key}'")

            new_config = replace(self._config, **updated_fields)
            new_config.validate()
            self._config = new_config
        else:
            raise TypeError(
                f"Expected WarningEngineConfig or dict, got {type(config).__name__}"
            )

    def reset(self) -> None:
        """Resets all internal FSM and debounce buffers to nominal baseline."""
        self._active_level = WarningLevel.NONE
        self._active_track_id = None
        self._hold_start_timestamp = 0.0
        self._consecutive_hits = {1: 0, 2: 0, 3: 0}
        self._consecutive_lower_hits = 0

    def process_risk_state(
        self,
        risk_state: CollisionRiskState,
        timestamp: float,
    ) -> WarningEvent:
        """
        Processes an instantaneous CollisionRiskState from UC-09 and executes UC-10 lifecycle logic.

        Args:
            risk_state: Output from IWarningPolicy.evaluate_risk().
            timestamp: Monotonic frame epoch timestamp in seconds.

        Returns:
            WarningEvent: Standardized actionable warning payload for HUD and audio bus.
        """
        # Map instantaneous risk to target warning level
        if risk_state.is_valid:
            target_level = _RISK_TO_WARNING_MAP.get(
                risk_state.risk_level, WarningLevel.NONE)
        else:
            target_level = WarningLevel.NONE

        target_rank = _WARNING_SEVERITY_RANK[target_level]
        current_rank = _WARNING_SEVERITY_RANK[self._active_level]

        # -----------------------------------------------------------------
        # 1. Update Hierarchical Cumulative Persistence Counters
        # -----------------------------------------------------------------
        for rank in (1, 2, 3):
            if target_rank >= rank:
                self._consecutive_hits[rank] += 1
            else:
                self._consecutive_hits[rank] = 0

        # Check if baseline threat continuity is established (hits >= min_activation_frames)
        base_qualified_rank = 0
        for rank in (3, 2, 1):
            if self._consecutive_hits[rank] >= self._config.min_activation_frames:
                base_qualified_rank = rank
                break

        # Fast-Track Escalation Rule:
        # If threat continuity is established, escalate immediately to peak threat (hits >= 1)
        if base_qualified_rank > 0:
            qualified_rank = 0
            for rank in (3, 2, 1):
                if self._consecutive_hits[rank] >= 1:
                    qualified_rank = rank
                    break
        else:
            qualified_rank = 0

        qualified_level = _RANK_TO_WARNING_MAP[qualified_rank]

        # -----------------------------------------------------------------
        # 2. Escalation Logic (Qualified Rank > Current Active Level)
        # -----------------------------------------------------------------
        if qualified_rank > current_rank:
            self._active_level = qualified_level
            self._active_track_id = risk_state.track_id
            self._hold_start_timestamp = timestamp
            self._consecutive_lower_hits = 0

        # -----------------------------------------------------------------
        # 3. Sustained Severity (Target Rank >= Current Active Level)
        # -----------------------------------------------------------------
        elif target_rank >= current_rank and self._active_level != WarningLevel.NONE:
            # Renew hold timer and maintain track continuity
            self._hold_start_timestamp = timestamp
            self._active_track_id = risk_state.track_id
            self._consecutive_lower_hits = 0

        # -----------------------------------------------------------------
        # 4. De-escalation Logic (Target Rank < Current Active Level)
        # -----------------------------------------------------------------
        else:
            self._consecutive_lower_hits += 1
            time_held = timestamp - self._hold_start_timestamp
            hold_expired = time_held >= self._config.hold_duration_sec

            # Consistent lower active hazard check:
            # If target risk is lower but still an active hazard (> NONE) for >= min_deescalation_frames
            consistent_lower_active = (
                target_rank > 0 and
                self._consecutive_lower_hits >= self._config.min_deescalation_frames
            )

            if hold_expired or consistent_lower_active:
                # Step down to the qualified level
                self._active_level = qualified_level
                self._active_track_id = (
                    risk_state.track_id if self._active_level != WarningLevel.NONE else None
                )
                self._hold_start_timestamp = timestamp
                self._consecutive_lower_hits = 0

        return WarningEvent(
            timestamp=timestamp,
            track_id=self._active_track_id if self._active_level != WarningLevel.NONE else risk_state.track_id,
            warning_level=self._active_level,
            is_active=(self._active_level != WarningLevel.NONE),
            source_risk=risk_state.risk_level,
            ttc_seconds=risk_state.ttc_seconds,
            distance_z_m=risk_state.distance_z_m,
        )
