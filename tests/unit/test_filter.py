"""
Unit Test Suite for In-Lane Relevance and CIPV Filter (src/kinematics/filter.py).

"""

from typing import Tuple
import pytest

from src.core.dto import TrackedVehicle
from src.kinematics.filter import InLaneRelevanceFilter


# =====================================================================
# Fixtures & Helpers
# =====================================================================

@pytest.fixture
def filter_inst() -> InLaneRelevanceFilter:
    """Provides a calibrated filter instance matching KITTI 640x192 setup."""
    return InLaneRelevanceFilter(
        fx=370.42,
        cx=312.89,
        lane_width=3.60,
        lateral_offset=0.0,
        min_depth=1.5,
        max_depth=80.0,
        lateral_margin=0.10,
        min_overlap_ratio=0.20,
        min_overlap_m=0.40,
        enable_range_taper=True,
    )


def create_track(
    track_id: int,
    box: Tuple[int, int, int, int],
    class_id: int = 0,
    class_name: str = "Car",
    confidence: float = 0.90,
    is_confirmed: bool = True,
) -> TrackedVehicle:
    """Helper to instantiate TrackedVehicle conforming to DTO schema."""
    return TrackedVehicle(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=box,
        is_confirmed=is_confirmed,
    )


# =====================================================================
# 1. Parameter Initialization & Validation (UT-FLT-01 to UT-FLT-03)
# =====================================================================

def test_ut_flt_01_standard_initialization(filter_inst):
    """UT-FLT-01: Verify default parameter assignment and internal state."""
    assert filter_inst.fx == 370.42
    assert filter_inst.cx == 312.89
    assert filter_inst.lane_width == 3.60
    assert filter_inst.lateral_offset == 0.0
    assert filter_inst.min_depth == 1.5
    assert filter_inst.max_depth == 80.0
    assert filter_inst.lateral_margin == 0.10
    assert filter_inst.min_overlap_ratio == 0.20
    assert filter_inst.min_overlap_m == 0.40
    assert filter_inst.enable_range_taper is True


def test_ut_flt_02_invalid_type_fx_raises_error():
    """UT-FLT-02: Verify exception raising on invalid fx type."""
    with pytest.raises((ValueError, TypeError)):
        InLaneRelevanceFilter(fx="not_a_number", cx=312.89)


def test_ut_flt_03_invalid_type_cx_raises_error():
    """UT-FLT-03: Verify exception raising on invalid cx type."""
    with pytest.raises((ValueError, TypeError)):
        InLaneRelevanceFilter(fx=370.42, cx="invalid")


# =====================================================================
# 2. Metric Lateral Geometry Calculations (UT-FLT-04 to UT-FLT-09)
# =====================================================================

def test_ut_flt_04_calculate_lateral_position_centered(filter_inst):
    """UT-FLT-04: Target centered on optical axis yields lateral X ~= 0.0."""
    box = (300, 50, 325, 90)
    u_c = (300 + 325) / 2.0
    expected_x = ((u_c - 312.89) * 20.0) / 370.42
    res = filter_inst.calculate_lateral_position(box, z_m=20.0)
    assert res == pytest.approx(expected_x, abs=1e-5)


def test_ut_flt_05_calculate_lateral_position_right(filter_inst):
    """UT-FLT-05: Target to the right of optical axis yields X > 0."""
    box = (400, 50, 500, 90)
    res = filter_inst.calculate_lateral_position(box, z_m=20.0)
    assert res > 0.0


def test_ut_flt_06_calculate_lateral_position_left(filter_inst):
    """UT-FLT-06: Target to the left of optical axis yields X < 0."""
    box = (100, 50, 200, 90)
    res = filter_inst.calculate_lateral_position(box, z_m=20.0)
    assert res < 0.0


def test_ut_flt_07_calculate_lateral_bounds_normal(filter_inst):
    """UT-FLT-07: Standard bounding box yields ordered metric bounds."""
    box = (250, 50, 350, 90)
    x_min, x_max, x_center = filter_inst.calculate_lateral_bounds(
        box, z_m=10.0)
    assert x_min < x_max
    assert x_center == pytest.approx((x_min + x_max) / 2.0, abs=1e-5)


def test_ut_flt_08_calculate_lateral_bounds_inverted(filter_inst):
    """UT-FLT-08: Inverted coordinate inputs (x1 > x2) are sorted cleanly."""
    box = (350, 50, 250, 90)
    x_min, x_max, x_center = filter_inst.calculate_lateral_bounds(
        box, z_m=10.0)
    assert x_min < x_max
    assert x_center == pytest.approx((x_min + x_max) / 2.0, abs=1e-5)


def test_ut_flt_09_calculate_lateral_bounds_zero_width(filter_inst):
    """UT-FLT-09: Degenerate zero-width box returns identical bounds."""
    box = (300, 50, 300, 90)
    x_min, x_max, x_center = filter_inst.calculate_lateral_bounds(
        box, z_m=10.0)
    assert x_min == x_max
    assert x_center == x_min


# =====================================================================
# 3. Corridor Boundaries & Range Tapering (UT-FLT-10 to UT-FLT-15)
# =====================================================================

def test_ut_flt_10_corridor_boundaries_short_range_no_taper(filter_inst):
    """UT-FLT-10: Short ranges (Z <= 20m) preserve unattenuated corridor width."""
    left_b, right_b = filter_inst.get_corridor_boundaries(z_m=15.0)
    assert left_b == pytest.approx(-1.90, abs=1e-5)
    assert right_b == pytest.approx(1.90, abs=1e-5)


def test_ut_flt_11_corridor_boundaries_mid_range_taper(filter_inst):
    """UT-FLT-11: Mid ranges (20m < Z < 55m) apply progressive linear taper."""
    left_b, right_b = filter_inst.get_corridor_boundaries(z_m=35.0)
    assert left_b == pytest.approx(-1.75, abs=1e-5)
    assert right_b == pytest.approx(1.75, abs=1e-5)


def test_ut_flt_12_corridor_boundaries_max_taper_cap(filter_inst):
    """UT-FLT-12: Ranges Z >= 55m clamp tapering at maximum 0.70m reduction."""
    left_b, right_b = filter_inst.get_corridor_boundaries(z_m=60.0)
    assert left_b == pytest.approx(-1.55, abs=1e-5)
    assert right_b == pytest.approx(1.55, abs=1e-5)


def test_ut_flt_13_corridor_boundaries_width_floor_clamping():
    """UT-FLT-13: Corridor width respects absolute lower floor of 2.40m."""
    flt = InLaneRelevanceFilter(
        fx=370.42, cx=312.89, lane_width=2.50, enable_range_taper=True
    )
    left_b, right_b = flt.get_corridor_boundaries(z_m=60.0)
    assert left_b == pytest.approx(-1.30, abs=1e-5)
    assert right_b == pytest.approx(1.30, abs=1e-5)


def test_ut_flt_14_corridor_boundaries_taper_disabled():
    """UT-FLT-14: Disabling range taper retains full width at long distances."""
    flt = InLaneRelevanceFilter(
        fx=370.42, cx=312.89, lane_width=3.60, enable_range_taper=False
    )
    left_b, right_b = flt.get_corridor_boundaries(z_m=50.0)
    assert left_b == pytest.approx(-1.90, abs=1e-5)
    assert right_b == pytest.approx(1.90, abs=1e-5)


def test_ut_flt_15_corridor_boundaries_lateral_offset():
    """UT-FLT-15: Lateral camera offset shifts both corridor boundaries."""
    flt = InLaneRelevanceFilter(
        fx=370.42, cx=312.89, lane_width=3.60, lateral_offset=0.50
    )
    left_b, right_b = flt.get_corridor_boundaries(z_m=10.0)
    assert left_b == pytest.approx(-1.40, abs=1e-5)
    assert right_b == pytest.approx(2.40, abs=1e-5)


# =====================================================================
# 4. In-Corridor Overlap & Footprint Gating (UT-FLT-16 to UT-FLT-22)
# =====================================================================

def test_ut_flt_16_vehicle_fully_inside_corridor(filter_inst):
    """UT-FLT-16: Footprint completely enclosed inside boundaries returns True."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=-0.8, x_max=0.8, z_m=10.0) is True


def test_ut_flt_17_vehicle_completely_outside_left(filter_inst):
    """UT-FLT-17: Footprint completely to the left of corridor returns False."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=-4.0, x_max=-2.5, z_m=10.0) is False


def test_ut_flt_18_vehicle_completely_outside_right(filter_inst):
    """UT-FLT-18: Footprint completely to the right of corridor returns False."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=2.5, x_max=4.0, z_m=10.0) is False


def test_ut_flt_19_vehicle_partial_overlap_qualifies_ratio(filter_inst):
    """UT-FLT-19: Partial overlap qualifying via ratio (>= 20%) returns True."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=1.5, x_max=2.5, z_m=10.0) is True


def test_ut_flt_20_vehicle_partial_overlap_qualifies_metric(filter_inst):
    """UT-FLT-20: Partial overlap qualifying via metric depth (>= 0.40m) returns True."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=1.45, x_max=4.45, z_m=10.0) is True


def test_ut_flt_21_vehicle_edge_clipping_rejected(filter_inst):
    """UT-FLT-21: Boundary edge clipping failing both criteria returns False."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=1.80, x_max=3.80, z_m=10.0) is False


def test_ut_flt_22_vehicle_degenerate_width(filter_inst):
    """UT-FLT-22: Degenerate width vehicle evaluated safely without zero-division."""
    assert filter_inst.is_vehicle_in_corridor(
        x_min=0.0, x_max=0.0, z_m=10.0) is False


# =====================================================================
# 5. Occlusion Resolution & CIPV Designation (UT-FLT-23 to UT-FLT-28)
# =====================================================================

def test_ut_flt_23_resolve_occlusion_empty_candidates(filter_inst):
    """UT-FLT-23: Empty candidate set returns None."""
    assert filter_inst._resolve_occlusion_and_select_cipv([]) is None


def test_ut_flt_24_resolve_occlusion_single_candidate(filter_inst):
    """UT-FLT-24: Single candidate returns its track ID directly."""
    cand = [{"track": create_track(1, (200, 50, 300, 100)), "z_m": 15.0}]
    assert filter_inst._resolve_occlusion_and_select_cipv(cand) == 1


def test_ut_flt_25_resolve_occlusion_multiple_no_overlap(filter_inst):
    """UT-FLT-25: Multiple non-overlapping candidates select target with minimum Z."""
    cand = [
        {"track": create_track(1, (100, 50, 150, 100)), "z_m": 25.0},
        {"track": create_track(2, (200, 50, 250, 100)), "z_m": 15.0},
    ]
    assert filter_inst._resolve_occlusion_and_select_cipv(cand) == 2


def test_ut_flt_26_resolve_occlusion_overlap_but_not_in_foreground(filter_inst):
    """UT-FLT-26: Overlapping targets without ground-contact delta retain minimum Z."""
    cand = [
        {"track": create_track(1, (200, 50, 300, 100)), "z_m": 15.0},
        {"track": create_track(2, (210, 40, 290, 105)), "z_m": 25.0},
    ]
    assert filter_inst._resolve_occlusion_and_select_cipv(cand) == 1


def test_ut_flt_27_resolve_occlusion_successful_foreground_override(filter_inst):
    """UT-FLT-27: Lower ground contact (y2) overrides noisy stereo depth."""
    cand = [
        {"track": create_track(1, (200, 50, 280, 80)), "z_m": 14.0},
        {"track": create_track(2, (210, 40, 290, 100)), "z_m": 15.0},
    ]
    assert filter_inst._resolve_occlusion_and_select_cipv(cand) == 2


def test_ut_flt_28_resolve_occlusion_degenerate_min_box_width(filter_inst):
    """UT-FLT-28: Candidate with zero image width handled safely."""
    cand = [
        {"track": create_track(1, (200, 50, 200, 80)), "z_m": 14.0},
        {"track": create_track(2, (210, 40, 290, 100)), "z_m": 15.0},
    ]
    assert filter_inst._resolve_occlusion_and_select_cipv(cand) == 1


# =====================================================================
# 6. End-to-End Filter Execution (UT-FLT-29 to UT-FLT-35)
# =====================================================================

def test_ut_flt_29_filter_vehicles_empty_tracks(filter_inst):
    """UT-FLT-29: Empty tracks input returns empty list and None CIPV."""
    states, cipv = filter_inst.filter_vehicles([], {})
    assert states == []
    assert cipv is None


def test_ut_flt_30_filter_vehicles_depth_none(filter_inst):
    """UT-FLT-30: Targets with None depth marked out-of-path safely."""
    trk = create_track(1, (200, 50, 300, 100))
    states, cipv = filter_inst.filter_vehicles([trk], {1: None})
    assert len(states) == 1
    assert states[0].track_id == 1
    assert states[0].z_m is None
    assert states[0].x_m is None
    assert states[0].is_in_path is False
    assert states[0].is_cipv is False
    assert cipv is None


def test_ut_flt_31_filter_vehicles_depth_below_min(filter_inst):
    """UT-FLT-31: Targets closer than min_depth are excluded."""
    trk = create_track(1, (200, 50, 300, 100))
    states, cipv = filter_inst.filter_vehicles([trk], {1: 1.0})
    assert states[0].is_in_path is False
    assert states[0].z_m == 1.0
    assert cipv is None


def test_ut_flt_32_filter_vehicles_depth_above_max(filter_inst):
    """UT-FLT-32: Targets farther than max_depth are excluded."""
    trk = create_track(1, (200, 50, 300, 100))
    states, cipv = filter_inst.filter_vehicles([trk], {1: 85.0})
    assert states[0].is_in_path is False
    assert states[0].z_m == 85.0
    assert cipv is None


def test_ut_flt_33_filter_vehicles_single_in_corridor(filter_inst):
    """UT-FLT-33: Single vehicle inside corridor designated as CIPV."""
    trk = create_track(1, (280, 50, 340, 100))
    states, cipv = filter_inst.filter_vehicles([trk], {1: 20.0})
    assert len(states) == 1
    assert states[0].is_in_path is True
    assert states[0].is_cipv is True
    assert cipv is not None
    assert cipv.track_id == 1


def test_ut_flt_34_filter_vehicles_single_outside_corridor(filter_inst):
    """UT-FLT-34: Single vehicle outside corridor marked out-of-path."""
    trk = create_track(2, (10, 50, 60, 100))
    states, cipv = filter_inst.filter_vehicles([trk], {2: 20.0})
    assert len(states) == 1
    assert states[0].is_in_path is False
    assert states[0].is_cipv is False
    assert cipv is None


def test_ut_flt_35_filter_vehicles_multiple_in_corridor_exclusive_cipv(filter_inst):
    """UT-FLT-35: Only closest vehicle marked in-path among multiple in-lane targets."""
    trk1 = create_track(1, (280, 50, 340, 100))
    trk2 = create_track(2, (290, 30, 330, 70))
    states, cipv = filter_inst.filter_vehicles(
        [trk1, trk2], {1: 15.0, 2: 30.0})
    assert len(states) == 2

    s1 = next(s for s in states if s.track_id == 1)
    s2 = next(s for s in states if s.track_id == 2)

    assert s1.is_in_path is True
    assert s1.is_cipv is True
    assert s2.is_in_path is False
    assert s2.is_cipv is False
    assert cipv is not None
    assert cipv.track_id == 1
