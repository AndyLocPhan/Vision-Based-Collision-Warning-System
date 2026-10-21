"""
Unit test suite for KinematicsCalculator using lightweight MagicMock objects.

"""

from unittest.mock import MagicMock
import numpy as np
import pytest

from src.kinematics.kinematicsCalculator import KinematicsCalculator


def make_mock_spatial_state(track_id: int = 1, x_m: float = 0.0, z_m: float = 30.0):
    """Generates a lightweight mock for VehicleSpatialState."""
    mock_state = MagicMock()
    mock_state.track_id = track_id
    mock_state.x_m = x_m
    mock_state.z_m = z_m
    return mock_state


@pytest.fixture
def calculator() -> KinematicsCalculator:
    """Provides a fresh KinematicsCalculator instance."""
    return KinematicsCalculator(
        window_size=6,
        min_samples=3,
        max_ttc=12.0,
        max_jump_m=2.5,
        closing_thresh_mps=0.15,
    )


class TestKinematicsRegression:
    """Verifies baseline velocity and TTC calculations."""

    def test_ut_kin_01_nominal_constant_closing_speed(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-01: Constant closing speed estimates v_rel, v_x, and TTC."""
        times = [100.0, 100.1, 100.2, 100.3, 100.4]
        z_coords = [30.0, 29.6, 29.2, 28.8, 28.4]
        x_coords = [0.0, 0.1, 0.2, 0.3, 0.4]

        cipv_mock = None
        for t, x, z in zip(times, x_coords, z_coords):
            cipv_mock = make_mock_spatial_state(track_id=1, x_m=x, z_m=z)
            calculator.update_trajectories([cipv_mock], timestamp=t)

        kinematics = calculator.compute_kinematics(
            cipv_mock, timestamp=times[-1])

        assert kinematics is not None
        assert kinematics.track_id == 1
        assert kinematics.distance_z == pytest.approx(28.4, abs=1e-3)
        assert kinematics.v_rel == pytest.approx(-4.0, abs=0.02)
        assert kinematics.v_rel_x == pytest.approx(1.0, abs=0.02)
        assert kinematics.ttc == pytest.approx(7.10, abs=0.02)
        assert kinematics.is_closing is True

    def test_ut_kin_02_window_size_truncation(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-02: History buffer caps strictly at window_size=6."""
        for i in range(10):
            mock_state = make_mock_spatial_state(
                track_id=2, x_m=0.0, z_m=50.0 - i)
            calculator.update_trajectories(
                [mock_state], timestamp=10.0 + (i * 0.1))

        buf = calculator._history[2]
        assert len(buf) == 6
        assert buf[0][0] == pytest.approx(10.4, abs=1e-4)
        assert buf[-1][0] == pytest.approx(10.9, abs=1e-4)


class TestKinematicsOutliersAndFallbacks:
    """Verifies outlier rejection and sample starvation guards."""

    def test_ut_kin_03_sample_starvation_returns_none_derivatives(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-03: Insufficient points (< min_samples) withholds v_rel and ttc."""
        state1 = make_mock_spatial_state(track_id=3, z_m=25.0)
        calculator.update_trajectories([state1], timestamp=1.0)
        res1 = calculator.compute_kinematics(state1, timestamp=1.0)

        assert res1 is not None
        assert res1.distance_z == 25.0
        assert res1.v_rel is None
        assert res1.ttc is None

        state2 = make_mock_spatial_state(track_id=3, z_m=24.8)
        calculator.update_trajectories([state2], timestamp=1.1)
        res2 = calculator.compute_kinematics(state2, timestamp=1.1)

        assert res2 is not None
        assert res2.v_rel is None
        assert res2.ttc is None

    def test_ut_kin_04_optical_depth_outlier_pruned(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-04: Single-frame depth jump (> max_jump_m) is filtered out."""
        times = [10.0, 10.1, 10.2, 10.3, 10.4]
        z_coords = [20.0, 19.7, 15.0, 19.1, 18.8]

        cipv_mock = None
        for t, z in zip(times, z_coords):
            cipv_mock = make_mock_spatial_state(track_id=4, z_m=z)
            calculator.update_trajectories([cipv_mock], timestamp=t)

        kinematics = calculator.compute_kinematics(
            cipv_mock, timestamp=times[-1])

        assert kinematics is not None
        assert kinematics.v_rel == pytest.approx(-3.0, abs=0.15)
        assert kinematics.ttc == pytest.approx(18.8 / 3.0, abs=0.35)

    def test_ut_kin_05_severe_noise_leaves_too_few_samples(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-05: Severe noise returning fewer than min_samples returns empty arrays."""
        times = np.array([1.0, 1.1, 1.2, 1.3])
        x_pts = np.array([0.0, 0.0, 0.0, 0.0])
        z_pts = np.array([10.0, 10.0, 50.0, 50.0])

        filtered_t, _, _ = calculator._filter_outliers(times, x_pts, z_pts)
        assert filtered_t.size == 0


class TestTTCGatingAndClamping:
    """Verifies directionality, deadbands, and maximum bounds on TTC."""

    def test_ut_kin_06_opening_headway_suppresses_ttc(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-06: Opening headway (v_rel > 0) sets ttc to None."""
        times = [1.0, 1.1, 1.2, 1.3]
        z_coords = [20.0, 20.2, 20.4, 20.6]

        cipv_mock = None
        for t, z in zip(times, z_coords):
            cipv_mock = make_mock_spatial_state(track_id=5, z_m=z)
            calculator.update_trajectories([cipv_mock], timestamp=t)

        kinematics = calculator.compute_kinematics(cipv_mock, timestamp=1.3)
        assert kinematics is not None
        assert kinematics.v_rel == pytest.approx(2.0, abs=0.02)
        assert kinematics.ttc is None
        assert kinematics.is_closing is False

    def test_ut_kin_07_speed_matched_deadband_suppresses_ttc(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-07: Closing slower than closing_thresh_mps (0.15 m/s) withholds TTC."""
        times = [1.0, 1.1, 1.2, 1.3]
        z_coords = [20.000, 19.995, 19.990, 19.985]

        cipv_mock = None
        for t, z in zip(times, z_coords):
            cipv_mock = make_mock_spatial_state(track_id=6, z_m=z)
            calculator.update_trajectories([cipv_mock], timestamp=t)

        kinematics = calculator.compute_kinematics(cipv_mock, timestamp=1.3)
        assert kinematics is not None
        assert kinematics.v_rel == pytest.approx(-0.05, abs=0.01)
        assert kinematics.ttc is None

    def test_ut_kin_08_ttc_upper_clamping(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-08: TTC values exceeding max_ttc (12.0s) are clamped."""
        times = [1.0, 1.1, 1.2, 1.3]
        z_coords = [50.3, 50.2, 50.1, 50.0]

        cipv_mock = None
        for t, z in zip(times, z_coords):
            cipv_mock = make_mock_spatial_state(track_id=7, z_m=z)
            calculator.update_trajectories([cipv_mock], timestamp=t)

        kinematics = calculator.compute_kinematics(cipv_mock, timestamp=1.3)
        assert kinematics is not None
        assert kinematics.ttc == pytest.approx(12.0, abs=1e-4)


class TestDefensiveEdgeCases:
    """Verifies edge cases, null handling, lifecycle, and denominator checks."""

    def test_ut_kin_09_upstream_depth_none_handling(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-09: VehicleSpatialState with z_m=None produces safe schema."""
        cipv_mock = make_mock_spatial_state(track_id=8, x_m=0.5, z_m=None)
        res = calculator.compute_kinematics(cipv_mock, timestamp=5.0)

        assert res is not None
        assert res.track_id == 8
        assert res.distance_z is None
        assert res.v_rel is None
        assert res.ttc is None

    def test_ut_kin_10_none_cipv_returns_none(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-10: cipv=None yields None output."""
        res = calculator.compute_kinematics(None, timestamp=1.0)
        assert res is None

    def test_ut_kin_11_empty_trajectories_update(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-11: update_trajectories handles empty lists and None coordinates."""
        calculator.update_trajectories([], timestamp=1.0)
        assert len(calculator._history) == 0

        mock_invalid = make_mock_spatial_state(track_id=9, x_m=None, z_m=None)
        calculator.update_trajectories([mock_invalid], timestamp=1.1)
        assert len(calculator._history) == 0

    def test_ut_kin_12_stale_tracks_evicted(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-12: Departed tracks are evicted from internal history."""
        state_a = make_mock_spatial_state(track_id=10, z_m=20.0)
        state_b = make_mock_spatial_state(track_id=11, z_m=30.0)

        # Frame 1: Tracks 10 and 11 present
        calculator.update_trajectories([state_a, state_b], timestamp=1.0)
        assert 10 in calculator._history
        assert 11 in calculator._history

        # Frame 2: Only Track 10 present; Track 11 departed
        calculator.update_trajectories([state_a], timestamp=1.1)
        assert 10 in calculator._history
        assert 11 not in calculator._history

    def test_ut_kin_13_reset_clears_all_state(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-13: reset() completely clears internal buffers."""
        state = make_mock_spatial_state(track_id=12, z_m=20.0)
        calculator.update_trajectories([state], timestamp=1.0)
        assert len(calculator._history) == 1

        calculator.reset()
        assert len(calculator._history) == 0

    def test_ut_kin_14_zero_time_variance_denominator(
        self, calculator: KinematicsCalculator
    ):
        """UT-KIN-14: Zero-variance in timestamps triggers numerical guard."""
        calculator._history[13] = [
            (5.0, 0.0, 20.0),
            (5.0, 0.0, 19.5),
            (5.0, 0.0, 19.0),
        ]
        vx, vz = calculator._estimate_derivatives(track_id=13)
        assert vx is None
        assert vz is None
