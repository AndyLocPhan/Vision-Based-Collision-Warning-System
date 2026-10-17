"""
Acceptance Test Suite for In-Lane Relevance and CIPV Filter (InLaneRelevanceFilter).

"""

from pathlib import Path
import pytest

from src.core.dto import TrackedVehicle, VehicleSpatialState
from src.kinematics.filter import InLaneRelevanceFilter
from tests.data.fixtures.filter_test_fixture_loader import FilterScenarioLoader

FIXTURES_DIR = Path(__file__).resolve().parent.parent / \
    "data" / "fixtures" / "filter_scenarios"


@pytest.fixture
def relevance_filter() -> InLaneRelevanceFilter:
    return InLaneRelevanceFilter(
        fx=370.42,
        cx=320.0,
        lane_width=3.60,
        lateral_offset=0.0,
        min_depth=1.5,
        max_depth=80.0,
        lateral_margin=0.10,
        min_overlap_ratio=0.20,
        min_overlap_m=0.40,
        enable_range_taper=True,
    )


# =====================================================================
# Acceptance Tests (AT-FLT-01 to AT-FLT-12)
# =====================================================================

def test_at_flt_01_nominal_lead_and_adjacent_traffic(relevance_filter):
    """
    AT-FLT-01 (Main Flow):
    Verifies that the filter identifies the nominal lead vehicle in the ego lane
    as the CIPV, while excluding traffic traveling in adjacent left and right lanes.
    """
    scenario = FilterScenarioLoader.load(
        FIXTURES_DIR / "scenario_01_nominal_lead_and_adjacent_traffic.json")
    tracks = scenario["frames_tracks"][0]
    depths = scenario["frames_depths"][0]
    gt = scenario["ground_truth"]

    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert cipv is not None, "Lead vehicle must be designated as CIPV"
    assert cipv.track_id == gt["expected_cipv_id"]
    assert cipv.is_cipv is True
    assert cipv.is_in_path is True

    states_by_id = {s.track_id: s for s in states}
    for trk_id in gt["excluded_track_ids"]:
        assert states_by_id[trk_id].is_in_path is False
        assert states_by_id[trk_id].is_cipv is False


def test_at_flt_02_adjacent_vehicle_cut_in_transition(relevance_filter):
    """
    AT-FLT-02 (Alternative Flow A2):
    Verifies that a vehicle cutting into the ego lane from an adjacent lane
    is recognized and takes over the CIPV designation from a farther lead car.
    """
    scenario = FilterScenarioLoader.load(
        FIXTURES_DIR / "scenario_02_cut_in_vehicle_transition.json")
    gt = scenario["ground_truth"]

    # Frame 0: Track 1 (at 25m) is CIPV; Track 2 (at 15m) is outside corridor in right lane
    states_f0, cipv_f0 = relevance_filter.filter_vehicles(
        scenario["frames_tracks"][0], scenario["frames_depths"][0]
    )
    assert cipv_f0 is not None
    assert cipv_f0.track_id == gt["f0_cipv_id"]

    # Frame 1: Track 2 cuts into ego lane and becomes new CIPV
    states_f1, cipv_f1 = relevance_filter.filter_vehicles(
        scenario["frames_tracks"][1], scenario["frames_depths"][1]
    )
    assert cipv_f1 is not None
    assert cipv_f1.track_id == gt["f1_cipv_id"]
    assert cipv_f1.z_m == pytest.approx(15.0, abs=0.1)


def test_at_flt_03_lead_cut_out_and_next_target_promotion(relevance_filter):
    """
    AT-FLT-03 (Alternative Flow A3):
    Verifies that when the primary lead vehicle changes lanes out of the travel path,
    the filter immediately releases it and promotes the next in-line vehicle to CIPV.
    """
    scenario = FilterScenarioLoader.load(
        FIXTURES_DIR / "scenario_03_lead_cut_out_and_next_target_promotion.json")
    gt = scenario["ground_truth"]

    # Frame 0: Car 1 at 15m is CIPV; Car 2 at 35m is following behind
    states_f0, cipv_f0 = relevance_filter.filter_vehicles(
        scenario["frames_tracks"][0], scenario["frames_depths"][0]
    )
    assert cipv_f0 is not None
    assert cipv_f0.track_id == gt["f0_cipv_id"]

    # Frame 1: Car 1 cuts out to left lane; Car 2 is promoted to CIPV
    states_f1, cipv_f1 = relevance_filter.filter_vehicles(
        scenario["frames_tracks"][1], scenario["frames_depths"][1]
    )
    assert cipv_f1 is not None
    assert cipv_f1.track_id == gt["f1_cipv_id"]
    assert cipv_f1.z_m == pytest.approx(35.0, abs=0.1)


def test_at_flt_04_curved_road_range_taper_exclusion(relevance_filter):
    """
    AT-FLT-04 (Alternative Flow A4):
    Verifies that range-dependent corridor tapering at long range (Z=55m)
    prevents an adjacent-lane vehicle on a curve from falsely triggering in-path relevance.
    """
    scenario = FilterScenarioLoader.load(
        FIXTURES_DIR / "scenario_04_curved_road_range_taper_exclusion.json")
    tracks = scenario["frames_tracks"][0]
    depths = scenario["frames_depths"][0]

    # With taper enabled (nominal filter)
    states_taper, cipv_taper = relevance_filter.filter_vehicles(tracks, depths)
    assert cipv_taper is None, "Curved adjacent vehicle must be excluded under range tapering"
    assert states_taper[0].is_in_path is False

    # Comparison: without taper, vehicle would falsely intrude
    flt_no_taper = InLaneRelevanceFilter(
        fx=370.42, cx=320.0, lane_width=3.60, lateral_margin=0.10, enable_range_taper=False
    )
    states_no_taper, cipv_no_taper = flt_no_taper.filter_vehicles(
        tracks, depths)
    assert cipv_no_taper is not None, "Vehicle would have leaked without taper"
    assert states_no_taper[0].is_in_path is True


def test_at_flt_05_clear_corridor_dense_adjacent_traffic(relevance_filter):
    """
    AT-FLT-05 (Alternative Flow A1):
    Verifies that when the ego travel lane is clear, the system indicates an open path (CIPV=None)
    even when adjacent lanes contain multiple vehicles.
    """
    scenario = FilterScenarioLoader.load(
        FIXTURES_DIR / "scenario_05_clear_corridor_dense_adjacent_traffic.json")
    tracks = scenario["frames_tracks"][0]
    depths = scenario["frames_depths"][0]

    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert cipv is None, "Corridor is clear; CIPV must be None"
    assert len(states) == 4
    for s in states:
        assert s.is_in_path is False
        assert s.is_cipv is False


def test_at_flt_06_perspective_occlusion_and_inverted_depth_resolution(relevance_filter):
    """
    AT-FLT-06 (Alternative Flow A5):
    Verifies that when stereo depth is noisy inverted between two overlapping vehicles,
    the filter resolves occlusion using bottom contact-patch height (y2), keeping the true
    foreground vehicle as the CIPV.
    """
    # Track 1 is physically in front on the road (y2 = 145), but noisy stereo reports 18.0m
    # Track 2 is in background (y2 = 120), but noisy stereo reports 14.0m
    t1_fg = TrackedVehicle(1, 0, "Car", 0.9, (290, 75, 350, 145), True)
    t2_bg = TrackedVehicle(2, 0, "Car", 0.9, (295, 70, 345, 120), True)

    noisy_depths = {1: 18.0, 2: 14.0}
    states, cipv = relevance_filter.filter_vehicles(
        [t1_fg, t2_bg], noisy_depths)

    assert cipv is not None
    assert cipv.track_id == 1, "Foreground vehicle (larger y2) must be selected"


def test_at_flt_07_operational_range_depth_gating(relevance_filter):
    """
    AT-FLT-07 (Alternative Flow A6):
    Verifies that targets with depths outside [1.5m, 80.0m] are safely excluded from
    corridor relevance and lateral projection.
    """
    t_near = TrackedVehicle(1, 0, "Car", 0.9, (300, 70, 340, 130), True)
    t_far = TrackedVehicle(2, 0, "Car", 0.9, (315, 85, 325, 110), True)
    t_valid = TrackedVehicle(3, 0, "Car", 0.9, (303, 80, 337, 130), True)

    depths = {
        1: 1.2,   # < 1.5m
        2: 85.0,  # > 80.0m
        3: 20.0,  # valid
    }

    states, cipv = relevance_filter.filter_vehicles(
        [t_near, t_far, t_valid], depths)

    assert cipv is not None
    assert cipv.track_id == 3

    states_by_id = {s.track_id: s for s in states}
    assert states_by_id[1].x_m is None
    assert states_by_id[1].is_in_path is False
    assert states_by_id[2].x_m is None
    assert states_by_id[2].is_in_path is False
    assert states_by_id[3].is_in_path is True


def test_at_flt_08_missing_or_unavailable_depth_handling(relevance_filter):
    """
    AT-FLT-08 (Alternative Flow A6):
    Verifies that vehicles with missing or None depth entries are safely classified as
    non-in-path without raising KeyError or crashing.
    """
    t_missing = TrackedVehicle(1, 0, "Car", 0.9, (300, 70, 340, 130), True)
    t_none = TrackedVehicle(2, 0, "Car", 0.9, (300, 70, 340, 130), True)

    depths = {2: None}  # Track 1 missing from dict, Track 2 mapped to None

    states, cipv = relevance_filter.filter_vehicles(
        [t_missing, t_none], depths)

    assert cipv is None
    assert len(states) == 2
    for s in states:
        assert s.x_m is None
        assert s.is_in_path is False
        assert s.is_cipv is False


def test_at_flt_09_lateral_metric_projection_precision(relevance_filter):
    """
    AT-FLT-09 (Main Flow, Step 1):
    Verifies mathematical accuracy of lateral metric coordinate calculation:
    X = ((u_center - cx) * Z) / fx.
    """
    box = (200, 60, 280, 120)  # u_center = 240.0
    z_m = 25.0
    expected_x = ((240.0 - 320.0) * 25.0) / 370.42

    x_calc = relevance_filter.calculate_lateral_position(box, z_m)
    assert x_calc == pytest.approx(expected_x, rel=1e-5)


def test_at_flt_10_dto_contract_compliance(relevance_filter):
    """
    AT-FLT-10 (Main Flow):
    Verifies that spatial states and CIPV conform strictly to VehicleSpatialState schema.
    """
    t = TrackedVehicle(5, 1, "Van", 0.88, (303, 80, 337, 130), True)
    depths = {5: 20.0}

    states, cipv = relevance_filter.filter_vehicles([t], depths)

    assert len(states) == 1
    s = states[0]
    assert isinstance(s, VehicleSpatialState)
    assert s.track_id == 5
    assert s.class_name == "Van"
    assert s.box == (303, 80, 337, 130)
    assert isinstance(s.z_m, float)
    assert isinstance(s.x_m, float)
    assert s.is_in_path is True
    assert s.is_cipv is True
    assert cipv == s


def test_at_flt_11_empty_track_input_graceful_handling(relevance_filter):
    """
    AT-FLT-11 (Exception Flow E1):
    Verifies that passing an empty track list returns an empty list and CIPV=None safely.
    """
    states, cipv = relevance_filter.filter_vehicles([], {})

    assert states == []
    assert cipv is None


def test_at_flt_12_lateral_offset_corridor_calibration():
    """
    AT-FLT-12 (Main Flow):
    Verifies that lateral_offset correctly translates corridor boundaries symmetrically.
    """
    flt_offset = InLaneRelevanceFilter(
        fx=370.42, cx=320.0, lane_width=3.60, lateral_offset=0.50, lateral_margin=0.10
    )
    left_b, right_b = flt_offset.get_corridor_boundaries(z_m=10.0)
    # half_w = 3.6/2 + 0.10 = 1.90m.
    # left_b = -1.90 + 0.50 = -1.40m, right_b = 1.90 + 0.50 = 2.40m
    assert left_b == pytest.approx(-1.40, abs=1e-4)
    assert right_b == pytest.approx(2.40, abs=1e-4)
