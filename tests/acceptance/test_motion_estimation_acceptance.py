"""
Acceptance Test Suite for UC-07: Estimate Relative Motion & Kinematics.

"""

from typing import Any, List, Optional, Tuple
import pytest

from src.core.dto import KinematicsData, VehicleSpatialState
from src.kinematics.kinematicsCalculator import KinematicsCalculator


# =====================================================================
# Fixtures & Scenario Data Generators
# =====================================================================

def make_spatial_state(
    track_id: int,
    z_m: Optional[float],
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
    """Provides a cleanly initialized KinematicsCalculator instance."""
    return KinematicsCalculator(
        window_size=6,
        min_samples=3,
        max_ttc=12.0,
        max_jump_m=2.5,
        closing_thresh_mps=0.15,
    )


@pytest.fixture
def closing_approach_data() -> List[Tuple[float, float, float]]:
    """Scenario Fixture: Constant closing approach at -4.0 m/s from 30m (dt = 0.1s, dz = -0.4m)."""
    return [
        (100.0, 0.0, 30.0),
        (100.1, 0.0, 29.6),
        (100.2, 0.0, 29.2),
        (100.3, 0.0, 28.8),
        (100.4, 0.0, 28.4),
        (100.5, 0.0, 28.0),
    ]


@pytest.fixture
def steady_following_data() -> List[Tuple[float, float, float]]:
    """Scenario Fixture: Speed-matched car-following at steady distance Z = 20.0m."""
    return [
        (100.0 + i * 0.1, 0.0, 20.0)
        for i in range(6)
    ]


@pytest.fixture
def opening_headway_data() -> List[Tuple[float, float, float]]:
    """Scenario Fixture: Lead vehicle accelerating away at +5.0 m/s (dt = 0.1s, dz = +0.5m)."""
    return [
        (100.0, 0.0, 15.0),
        (100.1, 0.0, 15.5),
        (100.2, 0.0, 16.0),
        (100.3, 0.0, 16.5),
        (100.4, 0.0, 17.0),
    ]


# =====================================================================
# 1. Main Flow: Nominal Motion Estimation (AT-MOT-01 to AT-MOT-05)
# =====================================================================

class TestMainFlowMotionEstimation:
    """Validates nominal tracking, speed differentiation, and buffer maintenance."""

    def test_at_mot_01_constant_closing_approach_velocity(
        self,
        calculator: KinematicsCalculator,
        closing_approach_data: List[Tuple[float, float, float]],
    ):
        """
        AT-MOT-01: Main Flow.
        Validates closing speed regression during a nominal lead vehicle approach.
        """
        results: List[KinematicsData] = []
        for t, x, z in closing_approach_data:
            state = make_spatial_state(track_id=1, x_m=x, z_m=z)
            calculator.update_trajectories([state], t)
            kin = calculator.compute_kinematics(state, t)
            assert kin is not None
            results.append(kin)

        # Verification: Frames 1 and 2 are in warm-up (N < 3 samples)
        assert results[0].v_rel is None
        assert results[1].v_rel is None

        # Verification: Frames 3 through 5 evaluate velocity to -4.0 m/s +/- 0.1 m/s
        for kin in results[2:]:
            assert kin.v_rel is not None
            assert pytest.approx(kin.v_rel, abs=0.1) == -4.0
            assert kin.distance_z is not None

    def test_at_mot_02_speed_matched_car_following_steady_headway(
        self,
        calculator: KinematicsCalculator,
        steady_following_data: List[Tuple[float, float, float]],
    ):
        """
        AT-MOT-02: Main Flow
        Validates that zero approach speed is detected during speed-matched following.
        """
        results = []
        for t, x, z in steady_following_data:
            state = make_spatial_state(track_id=1, x_m=x, z_m=z)
            calculator.update_trajectories([state], t)
            kin = calculator.compute_kinematics(state, t)
            results.append(kin)

        for kin in results[2:]:
            assert kin.v_rel is not None
            assert pytest.approx(kin.v_rel, abs=0.05) == 0.0

    def test_at_mot_03_opening_headway_separating_velocity(
        self,
        calculator: KinematicsCalculator,
        opening_headway_data: List[Tuple[float, float, float]],
    ):
        """
        AT-MOT-03: Main Flow.
        Validates positive separating speed estimation when the lead vehicle pulls away.
        """
        results = []
        for t, x, z in opening_headway_data:
            state = make_spatial_state(track_id=1, x_m=x, z_m=z)
            calculator.update_trajectories([state], t)
            kin = calculator.compute_kinematics(state, t)
            results.append(kin)

        for kin in results[2:]:
            assert kin.v_rel is not None
            assert pytest.approx(kin.v_rel, abs=0.1) == 5.0
            assert kin.distance_z is not None

    def test_at_mot_04_dual_axis_longitudinal_and_lateral_motion(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-04: Main Flow.
        Validates simultaneous estimation of forward closing speed and sideways lane drift.
        """
        trajectory = [
            (100.0, 0.00, 20.0),
            (100.1, 0.15, 19.7),
            (100.2, 0.30, 19.4),
            (100.3, 0.45, 19.1),
        ]

        kin = None
        for t, x, z in trajectory:
            state = make_spatial_state(track_id=2, x_m=x, z_m=z)
            calculator.update_trajectories([state], t)
            kin = calculator.compute_kinematics(state, t)

        assert kin is not None
        assert pytest.approx(kin.v_rel, abs=0.1) == -3.0
        assert pytest.approx(kin.v_rel_x, abs=0.1) == 1.5

    def test_at_mot_05_active_track_buffer_and_stale_track_eviction(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-05: Main Flow.
        Validates that history buffer stays capped at window_size and departed tracks are evicted.
        """
        # 1. Verify buffer capacity capping (window_size = 6)
        for i in range(8):
            s1 = make_spatial_state(track_id=1, x_m=0.0, z_m=30.0 - i * 0.5)
            s2 = make_spatial_state(track_id=2, x_m=3.5, z_m=25.0)
            calculator.update_trajectories([s1, s2], 100.0 + i * 0.1)

        assert len(calculator._history[1]) == 6
        assert len(calculator._history[2]) == 6

        # 2. Track 1 departs scene on frame 9 (only Track 2 observed)
        s2_latest = make_spatial_state(track_id=2, x_m=3.5, z_m=25.0)
        calculator.update_trajectories([s2_latest], 100.8)

        # Track 1 must be evicted from internal memory; Track 2 remains
        assert 1 not in calculator._history
        assert 2 in calculator._history


# =====================================================================
# 2. Alternative & Exception Flows (AT-MOT-06 to AT-MOT-09)
# =====================================================================

class TestAlternativeAndExceptionFlows:
    """Validates the 4 Alternative/Exception Flows directly matching the acceptance criteria."""

    def test_at_mot_06_missing_or_corrupted_distance_telemetry(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-06: Flow A1.
        Validates graceful degradation when depth measurement is None.
        """
        dropped_state = make_spatial_state(track_id=3, x_m=0.2, z_m=None)
        calculator.update_trajectories([dropped_state], 100.0)
        kin = calculator.compute_kinematics(dropped_state, 100.0)

        assert kin is not None
        assert kin.track_id == 3
        assert kin.distance_z is None
        assert kin.v_rel is None
        assert kin.v_rel_x is None

    def test_at_mot_07_insufficient_historical_samples_warmup(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-07: Flow A2.
        Validates distance passthrough while velocity initializes.
        """
        # Frame 1: Initial observation (N = 1)
        s1 = make_spatial_state(track_id=10, x_m=0.0, z_m=14.0)
        calculator.update_trajectories([s1], 100.0)
        k1 = calculator.compute_kinematics(s1, 100.0)
        assert k1.distance_z == 14.0
        assert k1.v_rel is None

        # Frame 2: Second observation (N = 2 < min_samples)
        s2 = make_spatial_state(track_id=10, x_m=0.0, z_m=13.7)
        calculator.update_trajectories([s2], 100.1)
        k2 = calculator.compute_kinematics(s2, 100.1)
        assert k2.distance_z == 13.7
        assert k2.v_rel is None

        # Frame 3: Third observation (N = 3 >= min_samples) -> Active estimation
        s3 = make_spatial_state(track_id=10, x_m=0.0, z_m=13.4)
        calculator.update_trajectories([s3], 100.2)
        k3 = calculator.compute_kinematics(s3, 100.2)
        assert k3.distance_z == 13.4
        assert k3.v_rel is not None

    def test_at_mot_08_optical_depth_outlier_spike_rejection(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-08: Flow A3.
        Validates that isolated depth spikes are rejected by median residual gating.
        """
        baseline = [
            (100.0, 0.0, 25.2),
            (100.1, 0.0, 25.1),
            (100.2, 0.0, 25.0),
        ]
        for t, x, z in baseline:
            s = make_spatial_state(track_id=1, x_m=x, z_m=z)
            calculator.update_trajectories([s], t)

        # Depth spikes abruptly from 25m down to 5m (residual = 20.0m > max_jump_m 2.5m)
        spike_state = make_spatial_state(track_id=1, x_m=0.0, z_m=5.0)
        calculator.update_trajectories([spike_state], 100.3)
        kin_spike = calculator.compute_kinematics(spike_state, 100.3)

        assert kin_spike is not None
        assert kin_spike.distance_z == 5.0  # Raw measurement passes through
        assert kin_spike.v_rel is not None
        # Must evaluate to the true baseline regression slope (-1.0 m/s), proving the spike was dropped
        assert pytest.approx(kin_spike.v_rel, abs=0.05) == -1.0

    def test_at_mot_09_identical_frame_timestamps_zero_division_guard(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-09: Flow A4.
        Validates that duplicate timestamps do not trigger division-by-zero crashes.
        """
        s = make_spatial_state(track_id=1, x_m=0.0, z_m=15.0)
        # Ingest 3 frames with identical timestamp (dt = 0.0s)
        calculator.update_trajectories([s], 100.0)
        calculator.update_trajectories([s], 100.0)
        calculator.update_trajectories([s], 100.0)

        kin = calculator.compute_kinematics(s, 100.0)
        assert kin is not None
        assert kin.distance_z == 15.0
        assert kin.v_rel is None


# =====================================================================
# 3. Boundary & Corridor Handling (AT-MOT-10)
# =====================================================================

class TestCorridorBoundaryHandling:
    """Validates clear-corridor signal propagation."""

    def test_at_mot_10_clear_roadway_corridor_handling(
        self, calculator: KinematicsCalculator
    ):
        """
        AT-MOT-10: Main Flow.
        Validates compute_kinematics returns None when no forward vehicle is detected.
        """
        bg_state = make_spatial_state(
            track_id=9, x_m=3.5, z_m=40.0, is_cipv=False)
        calculator.update_trajectories([bg_state], 100.0)

        kin = calculator.compute_kinematics(None, 100.0)
        assert kin is None
