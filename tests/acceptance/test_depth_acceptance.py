"""
Acceptance Test Suite for Stereo Depth Estimation Module (StereoDepthEstimator).

"""

from pathlib import Path
import numpy as np
import pytest

from src.core.dto import TrackedVehicle
from src.kinematics.depth import StereoDepthEstimator
from tests.data.fixtures.depth_test_fixture_loader import DepthScenarioLoader

FIXTURES_DIR = Path(__file__).resolve().parent.parent / \
    "data" / "fixtures" / "depth_scenarios"


@pytest.fixture
def depth_estimator() -> StereoDepthEstimator:
    return StereoDepthEstimator(
        fx=370.42,
        baseline=0.54,
        min_disparity=0.5,
        contact_patch_ratio=0.30,
        min_depth=1.5,
        max_depth=80.0,
        min_valid_pixels=15,
        num_disparities=128,
        block_size=5,
    )


# =====================================================================
# Acceptance Tests (AT-DEP-01 to AT-DEP-12)
# =====================================================================

def test_at_dep_01_nominal_lead_vehicle_distance_progression(depth_estimator):
    """
    AT-DEP-01 (Main Flow):
    Verifies continuous, accurate metric distance tracking as a lead vehicle
    approaches from 20m down to 10m across consecutive frames.
    """
    scenario = DepthScenarioLoader.load(
        FIXTURES_DIR / "scenario_01_nominal_lead_depth.json")
    tracks_by_frame = scenario["frames_tracks"]
    stereo_by_frame = scenario["frames_stereo"]
    gt_by_frame = scenario["frames_gt"]
    tol = scenario["ground_truth"]["tolerance_m"]

    for frame_idx in range(len(tracks_by_frame)):
        tracks = tracks_by_frame[frame_idx]
        img_l, img_r = stereo_by_frame[frame_idx]
        expected_z = gt_by_frame[frame_idx]["expected_depth_m"]

        depths, _ = depth_estimator.process_frame(tracks, img_l, img_r)

        assert 1 in depths, f"Frame {frame_idx}: Expected depth for track ID 1"
        assert depths[1] == pytest.approx(expected_z, abs=tol), (
            f"Frame {frame_idx}: Depth {depths[1]:.2f}m outside expected {expected_z:.2f}m"
        )


def test_at_dep_02_contact_patch_isolation_sky_suppression(depth_estimator):
    """
    AT-DEP-02 (Main Flow):
    Verifies that the estimator standardly extracts disparity from the lower 30% contact patch,
    rejecting transparent windows and background sky in the upper bounding box.
    """
    scenario = DepthScenarioLoader.load(
        FIXTURES_DIR / "scenario_02_contact_patch_isolation.json")
    tracks = scenario["frames_tracks"][0]
    img_l, img_r = scenario["frames_stereo"][0]
    expected_z = scenario["frames_gt"][0]["expected_depth_m"]
    tol = scenario["ground_truth"]["tolerance_m"]

    depths, _ = depth_estimator.process_frame(tracks, img_l, img_r)

    assert 1 in depths, "Target with sky background must resolve valid contact patch depth"
    assert depths[1] == pytest.approx(expected_z, abs=tol)


def test_at_dep_03_deep_shadow_glare_dropout(depth_estimator):
    """
    AT-DEP-03 (Alternative Flow A1):
    Verifies that a target in deep shadow or glare with unresolvable stereo
    texture is safely omitted rather than presenting speculative distances.
    """
    scenario = DepthScenarioLoader.load(
        FIXTURES_DIR / "scenario_03_shadow_glare_dropout.json")
    tracks = scenario["frames_tracks"][0]
    img_l, img_r = scenario["frames_stereo"][0]

    depths, _ = depth_estimator.process_frame(tracks, img_l, img_r)

    assert len(
        depths) == 0, "Untextured / dark target must be omitted from depth results"
    assert 1 not in depths


def test_at_dep_04_operational_range_gating_far_boundary(depth_estimator):
    """
    AT-DEP-04 (Alternative Flow A2):
    Verifies that targets beyond 80m are safely omitted while targets within range
    are correctly measured.
    """
    scenario = DepthScenarioLoader.load(
        FIXTURES_DIR / "scenario_04_operational_range_gating.json")
    tracks = scenario["frames_tracks"][0]
    img_l, img_r = scenario["frames_stereo"][0]
    gt = scenario["ground_truth"]

    depths, _ = depth_estimator.process_frame(tracks, img_l, img_r)

    for omitted_id in gt["omitted_track_ids"]:
        assert omitted_id not in depths, f"Track {omitted_id} (>80m) must be omitted"

    for valid_id in gt["valid_track_ids"]:
        assert valid_id in depths, f"Track {valid_id} must have valid depth"
        assert depths[valid_id] == pytest.approx(
            gt["expected_depth_track_2"], abs=0.5)


def test_at_dep_05_operational_range_gating_near_boundary(depth_estimator):
    """
    AT-DEP-05 (Alternative Flow A2):
    Verifies that targets closer than 1.5m are excluded by range gating.
    """
    # Synthesize disparity map yielding Z < 1.5m (d = 140px -> Z = 200.03 / 140 = 1.428m)
    disp_map = np.full((192, 640), 140.0, dtype=np.float32)
    trk_near = TrackedVehicle(1, 0, "Car", 0.9, (250, 60, 350, 140), True)

    depths = depth_estimator.estimate_track_depths([trk_near], disp_map)
    assert len(
        depths) == 0, "Target with Z < 1.5m must be excluded by range gating"


def test_at_dep_06_multi_vehicle_concurrent_depths(depth_estimator):
    """
    AT-DEP-06 (Main Flow):
    Verifies simultaneous, independent distance estimation for multiple vehicles
    traveling ahead at different depths.
    """
    scenario = DepthScenarioLoader.load(
        FIXTURES_DIR / "scenario_05_multi_vehicle_depths.json")
    tracks = scenario["frames_tracks"][0]
    img_l, img_r = scenario["frames_stereo"][0]
    gt = scenario["ground_truth"]
    tol = gt["tolerance_m"]

    depths, _ = depth_estimator.process_frame(tracks, img_l, img_r)

    assert len(
        depths) == 2, "Both forward vehicles must have valid distance measurements"
    assert depths[1] == pytest.approx(gt["expected_depths"]["1"], abs=tol)
    assert depths[2] == pytest.approx(gt["expected_depths"]["2"], abs=tol)


def test_at_dep_07_clear_roadway_idle_state(depth_estimator):
    """
    AT-DEP-07 (Alternative Flow A3):
    Verifies that the estimator remains idle and skips disparity calculation
    when zero vehicle tracks are present.
    """
    img_dummy = np.zeros((192, 640), dtype=np.uint8)
    depths, disp_map = depth_estimator.process_frame([], img_dummy, img_dummy)

    assert depths == {}, "Empty track input must produce an empty depth dictionary"
    assert disp_map.shape == (192, 640)
    assert np.all(
        disp_map == 0.0), "Disparity map must remain zeroed placeholder"


def test_at_dep_08_mathematical_triangulation_precision(depth_estimator):
    """
    AT-DEP-08 (Main Flow):
    Verifies analytical triangulation precision Z = (fx * B) / d.
    """
    fb = depth_estimator._fb_product
    test_disparities = [5.0, 10.0, 20.0, 40.0]

    for d in test_disparities:
        expected_z = fb / d
        disp_map = np.full((192, 640), d, dtype=np.float32)
        trk = TrackedVehicle(1, 0, "Car", 0.9, (200, 50, 300, 150), True)
        depths = depth_estimator.estimate_track_depths([trk], disp_map)

        assert 1 in depths
        assert depths[1] == pytest.approx(expected_z, rel=1e-5)


def test_at_dep_09_telemetry_contract_compliance(depth_estimator):
    """
    AT-DEP-09 (Main Flow):
    Verifies that output adheres strictly to Dict[int, float] schema.
    """
    disp_map = np.full((192, 640), 20.0, dtype=np.float32)
    trk = TrackedVehicle(7, 0, "Car", 0.85, (200, 50, 300, 150), True)

    depths = depth_estimator.estimate_track_depths([trk], disp_map)

    assert isinstance(depths, dict)
    assert 7 in depths
    assert isinstance(depths[7], float)
    assert depths[7] > 0.0


def test_at_dep_10_search_envelope_configuration():
    """
    AT-DEP-10 (Main Flow):
    Verifies that num_disparities is configured to 128 to support Z_min down to 1.575m.
    """
    estimator = StereoDepthEstimator(
        fx=370.42, baseline=0.54, num_disparities=128)
    assert estimator.matcher.getNumDisparities() == 128
    assert estimator.min_depth == 1.5
    assert estimator.max_depth == 80.0


def test_at_dep_11_calibration_parameter_validation_robustness():
    """
    AT-DEP-11 (Exception Flow E1):
    Verifies that constructor safely rejects invalid optical parameters.
    """
    with pytest.raises(ValueError, match="Focal length fx must be positive"):
        StereoDepthEstimator(fx=-10.0, baseline=0.54)

    with pytest.raises(ValueError, match="Baseline must be positive"):
        StereoDepthEstimator(fx=370.42, baseline=0.0)

    with pytest.raises(ValueError, match="num_disparities must be a multiple of 16"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, num_disparities=65)

    with pytest.raises(ValueError, match="block_size must be an odd integer >= 3"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, block_size=4)


def test_at_dep_12_median_filtering_speckle_noise_rejection(depth_estimator):
    """
    AT-DEP-12 (Main Flow):
    Verifies that median disparity aggregation rejects high-disparity impulse noise spikes.
    """
    # Create contact patch with true disparity 20.0 (Z=10m) corrupted by 25% noise spikes (d=80px)
    disp_map = np.full((192, 640), 20.0, dtype=np.float32)
    # Inject high disparity noise spikes in lower contact patch
    disp_map[120:150, 200:225] = 80.0

    trk = TrackedVehicle(1, 0, "Car", 0.9, (200, 50, 300, 150), True)
    depths = depth_estimator.estimate_track_depths([trk], disp_map)

    # Median will cleanly preserve 20.0 px (Z = 10.0m)
    assert 1 in depths
    assert depths[1] == pytest.approx(10.0, abs=0.1)
