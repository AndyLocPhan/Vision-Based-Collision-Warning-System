"""
Unit Test Suite for Stereo Depth Estimation Module (src/kinematics/depth.py).

"""

from typing import Tuple
import numpy as np
import pytest

from src.core.dto import TrackedVehicle
from src.kinematics.depth import StereoDepthEstimator


# =====================================================================
# Fixtures & Helpers
# =====================================================================

@pytest.fixture
def estimator() -> StereoDepthEstimator:
    """Setup StereoDepthEstimator test fixture"""
    return StereoDepthEstimator(
        fx=370.42,
        baseline=0.54,
        min_disparity=0.5,
        contact_patch_ratio=0.30,
        min_depth=2.0,
        max_depth=80.0,
        min_valid_pixels=15,
        num_disparities=64,
        block_size=5,
    )


def create_track(
    track_id: int,
    box: Tuple[int, int, int, int],
    class_id: int = 0,
    class_name: str = "Car",
    confidence: float = 0.90,
    is_confirmed: bool = True,
) -> TrackedVehicle:
    """Instantiates a TrackedVehicle DTO"""
    return TrackedVehicle(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=box,
        is_confirmed=is_confirmed,
    )


# =====================================================================
# Test Cases UT-DEP-01 to UT-DEP-26
# =====================================================================

def test_ut_dep_01_standard_initialization(estimator):
    """UT-DEP-01: Verify valid parameter assignment and fB product."""
    assert estimator.fx == 370.42
    assert estimator.baseline == 0.54
    assert estimator.min_disparity == 0.5
    assert estimator.contact_patch_ratio == 0.30
    assert estimator.min_depth == 2.0
    assert estimator.max_depth == 80.0
    assert estimator.min_valid_pixels == 15
    assert estimator._fb_product == pytest.approx(370.42 * 0.54, rel=1e-5)


def test_ut_dep_02_invalid_fx():
    """UT-DEP-02: Verify exception raising when fx <= 0."""
    with pytest.raises(ValueError, match="Focal length fx must be positive"):
        StereoDepthEstimator(fx=0.0, baseline=0.54)


def test_ut_dep_03_invalid_baseline():
    """UT-DEP-03: Verify exception raising when baseline <= 0."""
    with pytest.raises(ValueError, match="Baseline must be positive"):
        StereoDepthEstimator(fx=370.42, baseline=-0.10)


def test_ut_dep_04_invalid_contact_patch_ratio_zero_or_negative():
    """UT-DEP-04: Verify rejection of contact_patch_ratio <= 0.0."""
    with pytest.raises(ValueError, match="contact_patch_ratio must be in"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, contact_patch_ratio=0.0)


def test_ut_dep_05_invalid_contact_patch_ratio_greater_than_one():
    """UT-DEP-05: Verify rejection of contact_patch_ratio > 1.0."""
    with pytest.raises(ValueError, match="contact_patch_ratio must be in"):
        StereoDepthEstimator(fx=370.42, baseline=0.54,
                             contact_patch_ratio=1.05)


def test_ut_dep_06_num_disparities_not_divisible_by_16():
    """UT-DEP-06: Verify num_disparities multiple-of-16 constraint."""
    with pytest.raises(ValueError, match="num_disparities must be a multiple of 16"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, num_disparities=50)


def test_ut_dep_07_even_block_size():
    """UT-DEP-07: Verify rejection of even block size values."""
    with pytest.raises(ValueError, match="block_size must be an odd integer >= 3"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, block_size=4)


def test_ut_dep_08_block_size_smaller_than_three():
    """UT-DEP-08: Verify rejection of odd block sizes < 3."""
    with pytest.raises(ValueError, match="block_size must be an odd integer >= 3"):
        StereoDepthEstimator(fx=370.42, baseline=0.54, block_size=1)


def test_ut_dep_09_disparity_computation_bgr(estimator):
    """UT-DEP-09: Verify disparity map computation from 3-channel BGR images."""
    left_bgr = np.random.randint(0, 255, (192, 640, 3), dtype=np.uint8)
    right_bgr = np.random.randint(0, 255, (192, 640, 3), dtype=np.uint8)
    disp = estimator.compute_disparity_map(left_bgr, right_bgr)
    assert disp.shape == (192, 640)
    assert disp.dtype == np.float32


def test_ut_dep_10_disparity_computation_grayscale(estimator):
    """UT-DEP-10: Verify disparity map computation from 1-channel Grayscale images."""
    left_gray = np.random.randint(0, 255, (192, 640), dtype=np.uint8)
    right_gray = np.random.randint(0, 255, (192, 640), dtype=np.uint8)
    disp = estimator.compute_disparity_map(left_gray, right_gray)
    assert disp.shape == (192, 640)
    assert disp.dtype == np.float32


def test_ut_dep_11_homogeneous_patch_disparity(estimator):
    """UT-DEP-11: Verify extraction of true median disparity from uniform target."""
    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    box = (100, 50, 160, 110)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp == pytest.approx(10.0, abs=1e-4)


def test_ut_dep_12_contact_patch_bottom_isolation(estimator):
    """UT-DEP-12: Verify only bottom 30% of box is sampled, discarding upper noise."""
    disp_map = np.zeros((200, 200), dtype=np.float32)
    disp_map[0:70, 50:150] = 50.0   # Upper noise
    disp_map[70:100, 50:150] = 12.0  # Ground contact patch

    box = (50, 0, 150, 100)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp == pytest.approx(12.0, abs=1e-4)


def test_ut_dep_13_non_finite_disparity_filtering(estimator):
    """UT-DEP-13: Verify NaN and Inf disparity values are masked out."""
    disp_map = np.full((100, 100), 14.0, dtype=np.float32)
    disp_map[70:85, 20:40] = np.nan
    disp_map[85:90, 20:40] = np.inf

    box = (10, 0, 90, 100)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp == pytest.approx(14.0, abs=1e-4)


def test_ut_dep_14_sub_threshold_disparity_rejection(estimator):
    """UT-DEP-14: Verify disparity <= min_disparity (0.5 px) returns None."""
    disp_map = np.full((100, 100), 0.2, dtype=np.float32)
    box = (10, 10, 80, 80)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp is None


def test_ut_dep_15_insufficient_valid_pixels_rejection(estimator):
    """UT-DEP-15: Verify rejection when valid pixels in patch are fewer than 15."""
    disp_map = np.full((100, 100), 0.0, dtype=np.float32)
    disp_map[80:88, 50] = 10.0  # Exactly 8 valid pixels (threshold is 15)

    box = (40, 20, 60, 90)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp is None


def test_ut_dep_16_box_entirely_outside_bounds(estimator):
    """UT-DEP-16: Verify boxes completely outside frame return None without error."""
    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    box = (-50, -50, -10, -10)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp is None


def test_ut_dep_17_degenerate_zero_width_box(estimator):
    """UT-DEP-17: Verify zero-width box (x1 >= x2) returns None."""
    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    box = (100, 50, 100, 120)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp is None


def test_ut_dep_18_degenerate_zero_height_box(estimator):
    """UT-DEP-18: Verify zero-height box (y1 >= y2) returns None."""
    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    box = (50, 80, 120, 80)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp is None


def test_ut_dep_19_partially_out_of_bounds_clamping(estimator):
    """UT-DEP-19: Verify bounding boxes extending past frame boundary are clamped."""
    disp_map = np.full((192, 640), 15.0, dtype=np.float32)
    box = (600, 100, 700, 180)  # Box extends past right edge (W = 640)
    med_disp = estimator.extract_patch_disparity(box, disp_map)
    assert med_disp == pytest.approx(15.0, abs=1e-4)


def test_ut_dep_20_metric_depth_calculation_accuracy(estimator):
    """UT-DEP-20: Verify exact mathematical metric distance Z = fB / d."""
    target_z = 20.0
    disp_val = estimator._fb_product / target_z

    disp_map = np.full((192, 640), disp_val, dtype=np.float32)
    tracks = [create_track(track_id=1, box=(200, 50, 300, 150))]

    depths = estimator.estimate_track_depths(tracks, disp_map)
    assert 1 in depths
    assert depths[1] == pytest.approx(target_z, rel=1e-4)


def test_ut_dep_21_minimum_depth_gating(estimator):
    """UT-DEP-21: Verify targets closer than min_depth (2.0 m) are excluded."""
    disp_map = np.full((192, 640), 150.0,
                       dtype=np.float32)  # Z ≈ 1.33 m (< 2.0 m)
    tracks = [create_track(track_id=2, box=(200, 50, 300, 150))]

    depths = estimator.estimate_track_depths(tracks, disp_map)
    assert 2 not in depths


def test_ut_dep_22_maximum_depth_gating(estimator):
    """UT-DEP-22: Verify targets farther than max_depth (80.0 m) are excluded."""
    disp_map = np.full(
        (192, 640), 1.5, dtype=np.float32)  # Z ≈ 133.35 m (> 80.0 m)
    tracks = [create_track(track_id=3, box=(200, 50, 300, 150))]

    depths = estimator.estimate_track_depths(tracks, disp_map)
    assert 3 not in depths


def test_ut_dep_23_unextractable_patch_disparity_bypass(estimator):
    """UT-DEP-23: Verify tracks with None patch disparity are safely bypassed."""
    disp_map = np.zeros((192, 640), dtype=np.float32)
    tracks = [create_track(track_id=4, box=(100, 50, 200, 150))]

    depths = estimator.estimate_track_depths(tracks, disp_map)
    assert 4 not in depths
    assert depths == {}


def test_ut_dep_24_non_positive_disparity_bypass(estimator, monkeypatch):
    """UT-DEP-24: Verify tracks with non-positive disparity (<= 0) are skipped."""
    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    tracks = [create_track(track_id=5, box=(100, 50, 200, 150))]

    monkeypatch.setattr(
        estimator, "extract_patch_disparity", lambda *args, **kwargs: 0.0
    )

    depths = estimator.estimate_track_depths(tracks, disp_map)
    assert 5 not in depths
    assert depths == {}


def test_ut_dep_25_empty_tracks_skips_sgbm_computation(estimator):
    """UT-DEP-25: Verify process_frame skips SGBM compute when tracks list is empty."""
    left = np.zeros((192, 640, 3), dtype=np.uint8)
    right = np.zeros((192, 640, 3), dtype=np.uint8)

    depths, disp_map = estimator.process_frame([], left, right)
    assert depths == {}
    assert disp_map.shape == (192, 640)
    assert np.all(disp_map == 0.0)


def test_ut_dep_26_process_frame_end_to_end_with_tracks(estimator):
    """UT-DEP-26: Verify complete process_frame execution when tracks are present."""
    left = np.random.randint(0, 255, (192, 640, 3), dtype=np.uint8)
    right = np.roll(left, shift=-10, axis=1)

    tracks = [create_track(track_id=10, box=(200, 60, 320, 160))]
    depths, disp_map = estimator.process_frame(tracks, left, right)

    assert disp_map.shape == (192, 640)
    assert disp_map.dtype == np.float32
    assert isinstance(depths, dict)
