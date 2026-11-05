"""
Acceptance Test Suite for UC-08: Calculate Time-to-Collision (TTC).

"""

from typing import Any, Optional
import pytest

from src.core.dto import KinematicsData, VehicleSpatialState
from src.kinematics.kinematicsCalculator import KinematicsCalculator


# =====================================================================
# Fixtures & Helper Factories
# =====================================================================

def make_spatial_state(
    track_id: int = 1,
    z_m: Optional[float] = 20.0,
    x_m: Optional[float] = 0.0,
    class_name: str = "car",
    box: Any = (100, 100, 200, 200),
    is_in_path: bool = True,
    is_cipv: bool = True,
) -> VehicleSpatialState:
    """Helper factory for instantiating VehicleSpatialState DTOs with perception defaults."""
    return VehicleSpatialState(
        track_id=track_id,
        class_name=class_name,
        box=box,
        x_m=x_m,
        z_m=z_m,
        is_in_path=is_in_path,
        is_cipv=is_cipv,
    )


@pytest.fixture
def calculator() -> KinematicsCalculator:
    """Provides a fresh KinematicsCalculator configured with nominal TTC thresholds."""
    return KinematicsCalculator(
        window_size=6,
        min_samples=3,
        max_ttc=12.0,
        max_jump_m=2.5,
        closing_thresh_mps=0.15,
    )


# =====================================================================
# 1. Main Flow: Nominal Closing TTC & Horizon Clamping
# =====================================================================

class TestTtcMainFlow:
    """Validates nominal Time-to-Collision calculation, scaling, and horizon clamping."""

    def test_at_ttc_01_moderate_closing_approach_ttc(self, calculator: KinematicsCalculator):
        """
        AT-TTC-01: Main Flow.
        Validates accurate TTC computation during a moderate closing encounter.
        """
        # Vehicle closing at -3.0 m/s (delta Z = -0.3m per 0.1s frame)
        trajectory = [(100.0, 18.0), (100.1, 17.7), (100.2, 17.4)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == -3.0
        assert kin.ttc is not None
        # Theoretical TTC = 17.4m / 3.0 m/s = 5.80s
        assert pytest.approx(kin.ttc, abs=0.05) == (17.4 / 3.0)

    def test_at_ttc_02_rapid_emergency_closing_ttc(self, calculator: KinematicsCalculator):
        """
        AT-TTC-02: Main Flow.
        Validates low-TTC calculation during an aggressive closing encounter.
        """
        # Vehicle closing fast at -8.0 m/s (delta Z = -0.8m per 0.1s frame)
        trajectory = [(100.0, 16.0), (100.1, 15.2), (100.2, 14.4)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == -8.0
        assert kin.ttc is not None
        # Theoretical TTC = 14.4m / 8.0 m/s = 1.80s
        assert pytest.approx(kin.ttc, abs=0.05) == (14.4 / 8.0)

    def test_at_ttc_03_distant_slow_closing_horizon_clamping(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-03: Main Flow.
        Validates clamping of raw TTC to max_ttc (12.0s) during distant slow approaches.
        """
        # Vehicle at 30m closing at -0.5 m/s (raw theoretical TTC = 29.9 / 0.5 = 59.8s)
        trajectory = [(100.0, 30.0), (100.1, 29.95), (100.2, 29.90)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == -0.5
        # Must be clamped strictly to max_ttc = 12.0s
        assert kin.ttc == 12.0

    def test_at_ttc_04_exact_horizon_clamping_boundary(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-04: Main Flow.
        Validates behavior when raw calculated TTC matches exactly the 12.0s boundary.
        """
        # Vehicle at 24.0m closing at -2.0 m/s (raw theoretical TTC = 24.0 / 2.0 = 12.0s)
        trajectory = [(100.0, 24.4), (100.1, 24.2), (100.2, 24.0)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == -2.0
        assert kin.ttc == 12.0


# =====================================================================
# 2. Alternative & Exception Flows: Suppression & Safeguards
# =====================================================================

class TestTtcAlternativeAndExceptionFlows:
    """Validates TTC suppression for opening headways, cruising deadbands, and sensor dropouts."""

    def test_at_ttc_05_opening_headway_ttc_suppression(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-05: Flow A1.
        Validates that TTC is suppressed (None) when the lead vehicle pulls away.
        """
        # Vehicle accelerating away at +4.0 m/s (delta Z = +0.4m per 0.1s frame)
        trajectory = [(100.0, 15.0), (100.1, 15.4), (100.2, 15.8)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == 4.0
        # Positive relative velocity must never produce a collision countdown
        assert kin.ttc is None

    def test_at_ttc_06_speed_matched_cruising_ttc_suppression(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-06: Flow A1.
        Validates that TTC is suppressed (None) when following at a steady headway.
        """
        # Steady distance Z = 20.0m across all frames (v_rel = 0.0 m/s)
        trajectory = [(100.0, 20.0), (100.1, 20.0), (100.2, 20.0)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.05) == 0.0
        # Non-closing trajectory must set TTC to None
        assert kin.ttc is None

    def test_at_ttc_07_cruising_deadband_closing_threshold_gating(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-07: Flow A1.
        Validates that closing speed below 0.15 m/s suppresses TTC calculation.
        """
        # Closing very slowly at -0.10 m/s (delta Z = -0.01m per 0.1s frame)
        trajectory = [(100.0, 20.0), (100.1, 19.99), (100.2, 19.98)]
        kin: Optional[KinematicsData] = None

        for t, z in trajectory:
            s = make_spatial_state(track_id=1, z_m=z)
            calculator.update_trajectories([s], t)
            kin = calculator.compute_kinematics(s, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.02) == -0.10
        # Closing rate below 0.15 m/s is deemed cruising deadband -> TTC must be None
        assert kin.ttc is None

    def test_at_ttc_08_missing_metric_distance_telemetry(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-08: Flow A2.
        Validates graceful degradation when stereo depth measurement is None.
        """
        s = make_spatial_state(track_id=1, z_m=None)
        calculator.update_trajectories([s], 100.0)
        kin = calculator.compute_kinematics(s, 100.0)

        assert kin is not None
        assert kin.track_id == 1
        assert kin.distance_z is None
        assert kin.v_rel is None
        assert kin.ttc is None

    def test_at_ttc_09_clear_corridor_null_lead_vehicle(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-09: Flow A2.
        Validates that compute_kinematics immediately returns None when path is clear.
        """
        kin = calculator.compute_kinematics(None, 100.0)
        assert kin is None

    def test_at_ttc_10_initializing_motion_buffer_warmup(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-10: Flow A3.
        Validates that TTC is withheld during warm-up frames while distance passes through.
        """
        # Frame 1 (N = 1)
        s1 = make_spatial_state(track_id=1, z_m=20.0)
        calculator.update_trajectories([s1], 100.0)
        k1 = calculator.compute_kinematics(s1, 100.0)
        assert k1.distance_z == 20.0
        assert k1.v_rel is None
        assert k1.ttc is None

        # Frame 2 (N = 2 < min_samples)
        s2 = make_spatial_state(track_id=1, z_m=19.7)
        calculator.update_trajectories([s2], 100.1)
        k2 = calculator.compute_kinematics(s2, 100.1)
        assert k2.distance_z == 19.7
        assert k2.v_rel is None
        assert k2.ttc is None

        # Frame 3 (N = 3 >= min_samples) -> Velocity and TTC become active
        s3 = make_spatial_state(track_id=1, z_m=19.4)
        calculator.update_trajectories([s3], 100.2)
        k3 = calculator.compute_kinematics(s3, 100.2)
        assert k3.distance_z == 19.4
        assert k3.v_rel is not None
        assert k3.ttc is not None

    def test_at_ttc_11_zero_relative_velocity_singularity_guard(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-TTC-11: Flow A4.
        Validates mathematical protection against division-by-zero under frozen frame timestamps.
        """
        s = make_spatial_state(track_id=1, z_m=15.0)
        # Ingest 3 frames with duplicate timestamps (dt = 0.0s)
        calculator.update_trajectories([s], 100.0)
        calculator.update_trajectories([s], 100.0)
        calculator.update_trajectories([s], 100.0)

        kin = calculator.compute_kinematics(s, 100.0)
        assert kin is not None
        assert kin.distance_z == 15.0
        # Denominator check abs(denom) < 1e-6 must safely suppress velocity and TTC
        assert kin.v_rel is None
        assert kin.ttc is None
