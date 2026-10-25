"""
Integration Test Suite
ByteVehicleTracker -> StereoDepthEstimator -> InLaneRelevanceFilter
"""

from typing import List, Tuple
import numpy as np
import pytest

from src.core.dto import BoundingBox2D, TrackedVehicle
from src.perception.tracker import ByteVehicleTracker
from src.kinematics.depth import StereoDepthEstimator
from src.kinematics.filter import InLaneRelevanceFilter


# =====================================================================
# Fixtures & Helpers
# =====================================================================

@pytest.fixture
def subsystem() -> Tuple[ByteVehicleTracker, StereoDepthEstimator, InLaneRelevanceFilter]:
    """Initializes calibrated Tier 1 components matching KITTI 640x192 setup."""
    tracker = ByteVehicleTracker(
        high_thresh=0.45,
        low_thresh=0.15,
        match_thresh=0.70,
        max_lost_frames=3,
        min_confirm_hits=2,
    )
    depth_estimator = StereoDepthEstimator(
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
    relevance_filter = InLaneRelevanceFilter(
        fx=370.42,
        cx=312.89,
        lane_width=3.60,
        lateral_offset=0.0,
        min_depth=2.0,
        max_depth=80.0,
        lateral_margin=0.10,
        min_overlap_ratio=0.20,
        min_overlap_m=0.40,
        enable_range_taper=True,
    )
    tracker.reset()
    return tracker, depth_estimator, relevance_filter


def create_detection(
    box: Tuple[int, int, int, int],
    confidence: float = 0.85,
    class_id: int = 0,
    class_name: str = "Car",
) -> BoundingBox2D:
    """Helper to instantiate BoundingBox2D strictly adhering to src/core/dto.py."""
    return BoundingBox2D(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=box,
    )


def advance_tracker(
    tracker: ByteVehicleTracker,
    detections_per_frame: List[List[BoundingBox2D]],
) -> List[TrackedVehicle]:
    """Feeds sequential frames of detections to tracker and returns confirmed tracks."""
    tracks = []
    for dets in detections_per_frame:
        tracks = tracker.update(dets)
    return tracks


# =====================================================================
# 1. Normal Behavior (IT-KIN-01 to IT-KIN-06)
# =====================================================================

def test_it_kin_01_nominal_two_frame_confirmation_and_cipv(subsystem):
    """IT-KIN-01: Two consecutive frames promote detection to confirmed track, depth, and CIPV."""
    tracker, depth_estimator, relevance_filter = subsystem
    box = (280, 60, 345, 130)  # Centered in corridor (cx=312.89)
    det = create_detection(box=box, confidence=0.85,
                           class_id=0, class_name="Car")
    empty_frame = np.zeros((192, 640, 3), dtype=np.uint8)

    # Frame 1: Tentative (hits=1 < 2) -> Depth and filter receive empty tracks
    t1 = tracker.update([det])
    d1, _ = depth_estimator.process_frame(t1, empty_frame, empty_frame)
    s1, c1 = relevance_filter.filter_vehicles(t1, d1)
    assert len(t1) == 0
    assert d1 == {}
    assert s1 == []
    assert c1 is None

    # Frame 2: Confirmed (hits=2 >= 2) -> Pipeline produces active track, depth, and CIPV
    t2 = tracker.update([det])
    assert len(t2) == 1
    assert t2[0].track_id == 1
    assert t2[0].is_confirmed is True

    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(t2, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t2, depths)

    assert 1 in depths
    assert depths[1] == pytest.approx(20.00268, rel=1e-3)
    assert len(states) == 1
    assert states[0].is_in_path is True
    assert states[0].is_cipv is True
    assert cipv is not None
    assert cipv.track_id == 1


def test_it_kin_02_low_confidence_stage2_association(subsystem):
    """IT-KIN-02: Existing confirmed track associates with low-confidence detection in Stage 2."""
    tracker, depth_estimator, relevance_filter = subsystem
    box = (280, 60, 345, 130)
    det_high = create_detection(box=box, confidence=0.80)
    det_low = create_detection(
        box=(282, 60, 347, 130), confidence=0.25)  # 0.15 <= conf < 0.45

    # Establish confirmed track in frames 1 & 2
    tracker.update([det_high])
    t2 = tracker.update([det_high])
    assert len(t2) == 1

    # Frame 3: Vehicle matched via Stage 2 low-confidence detection
    t3 = tracker.update([det_low])
    assert len(t3) == 1
    assert t3[0].track_id == 1

    disp_map = np.full((192, 640), 12.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(t3, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t3, depths)

    assert 1 in depths
    assert depths[1] == pytest.approx(16.67, rel=1e-3)
    assert cipv is not None
    assert cipv.track_id == 1


def test_it_kin_03_multiple_vehicles_in_corridor_exclusive_cipv(subsystem):
    """IT-KIN-03: Two in-corridor vehicles yield strictly one CIPV (the closer vehicle)."""
    tracker, depth_estimator, relevance_filter = subsystem
    # Car 1 (Closer): x=[280, 340], disp=15.0px -> Z ~= 13.3m
    det1 = create_detection(box=(280, 60, 340, 120), confidence=0.85)
    # Car 2 (Further): x=[290, 335], disp=8.0px -> Z ~= 25.0m
    det2 = create_detection(box=(290, 40, 335, 80), confidence=0.85)

    advance_tracker(tracker, [[det1, det2], [det1, det2]])
    t2 = tracker.update([det1, det2])
    assert len(t2) == 2

    disp_map = np.zeros((192, 640), dtype=np.float32)
    disp_map[102:120, 280:340] = 15.0  # Car 1 contact patch
    # Car 2 has full body disparity so unoccluded upper rows (40..56) sample 8.0px
    disp_map[40:80, 290:335] = 8.0

    depths = depth_estimator.estimate_track_depths(t2, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t2, depths)

    assert len(depths) == 2
    assert len(states) == 2
    assert cipv is not None
    assert cipv.track_id == t2[0].track_id  # Car 1 is closest
    assert cipv.z_m == pytest.approx((370.42 * 0.54) / 15.0, rel=1e-3)

    # Strictly 1 vehicle flagged as in_path
    in_path_count = sum(1 for s in states if s.is_in_path)
    assert in_path_count == 1


def test_it_kin_04_adjacent_lane_vehicle_excluded_from_cipv(subsystem):
    """IT-KIN-04: Vehicles in adjacent lanes do not interfere with ego CIPV designation."""
    tracker, depth_estimator, relevance_filter = subsystem
    # Ego vehicle: centered at x=[290, 340], disp=10.0px (Z ~= 20.0m)
    det_ego = create_detection(box=(290, 60, 340, 120), confidence=0.85)
    # Adjacent vehicle: far left at x=[20, 80], disp=20.0px (Z ~= 10.0m - closer but in another lane)
    det_adj = create_detection(box=(20, 60, 80, 120), confidence=0.85)

    advance_tracker(tracker, [[det_ego, det_adj], [det_ego, det_adj]])
    t2 = tracker.update([det_ego, det_adj])
    assert len(t2) == 2

    disp_map = np.zeros((192, 640), dtype=np.float32)
    disp_map[102:120, 290:340] = 10.0
    disp_map[102:120, 20:80] = 20.0

    depths = depth_estimator.estimate_track_depths(t2, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t2, depths)

    assert cipv is not None
    assert cipv.track_id == t2[0].track_id
    assert cipv.z_m == pytest.approx((370.42 * 0.54) / 10.0, rel=1e-3)


def test_it_kin_05_kalman_coasting_across_missed_frame(subsystem):
    """IT-KIN-05: Single missed frame maintains track via Kalman extrapolation and re-associates."""
    tracker, depth_estimator, relevance_filter = subsystem
    det = create_detection(box=(280, 60, 340, 120), confidence=0.85)

    advance_tracker(tracker, [[det], [det]])

    # Frame 3: Missed frame -> Track transitions to internal LOST state
    t_missed = tracker.update([])
    assert len(t_missed) == 0

    # Frame 4: Redetection -> Re-associates with coasted track, retaining track_id = 1
    t_recovered = tracker.update([det])
    assert len(t_recovered) == 1
    assert t_recovered[0].track_id == 1

    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(t_recovered, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t_recovered, depths)

    assert 1 in depths
    assert cipv is not None
    assert cipv.track_id == 1


def test_it_kin_06_occlusion_disambiguation_foreground_priority(subsystem):
    """IT-KIN-06: Integrated occlusion resolution prioritizes foreground base over noisy depth."""
    tracker, depth_estimator, relevance_filter = subsystem
    # Car A (Lead, in front): box y2=115, noisy disparity 10.0 px (Z = 20.0m)
    det_a = create_detection(box=(280, 50, 340, 115), confidence=0.85)
    # Car B (Behind, occluded): box y2=85, disparity 11.0 px (Z = 18.2m - closer due to noise)
    det_b = create_detection(box=(285, 30, 335, 85), confidence=0.85)

    advance_tracker(tracker, [[det_a, det_b], [det_a, det_b]])
    t2 = tracker.update([det_a, det_b])

    disp_map = np.zeros((192, 640), dtype=np.float32)
    disp_map[95:115, 280:340] = 10.0  # Car A depth
    disp_map[68:85, 285:335] = 11.0   # Car B noisy depth

    depths = depth_estimator.estimate_track_depths(t2, disp_map)
    states, cipv = relevance_filter.filter_vehicles(t2, depths)

    assert cipv is not None
    # Ground contact (y2=115 vs 85) selects Car A
    assert cipv.track_id == t2[0].track_id


# =====================================================================
# 2. Error Handling (IT-KIN-07 to IT-KIN-12)
# =====================================================================

def test_it_kin_07_invalid_detection_payload_type(subsystem):
    """IT-KIN-07: Passing non-list detection payload raises TypeError."""
    tracker, _, _ = subsystem
    with pytest.raises(TypeError, match="Detections payload must be a list"):
        tracker.update("invalid_payload")


def test_it_kin_08_invalid_detection_item_type(subsystem):
    """IT-KIN-08: Passing non-BoundingBox2D item in detection list raises TypeError."""
    tracker, _, _ = subsystem
    with pytest.raises(TypeError, match="must be a BoundingBox2D instance"):
        tracker.update([{"box": (10, 20, 30, 40), "confidence": 0.8}])


def test_it_kin_09_malformed_box_dimension(subsystem):
    """IT-KIN-09: Box tuple with length != 4 raises ValueError."""
    tracker, _, _ = subsystem
    det = BoundingBox2D(class_id=0, class_name="Car",
                        confidence=0.8, box=(10, 20, 30))
    with pytest.raises(ValueError, match="malformed box tuple"):
        tracker.update([det])


def test_it_kin_10_non_integer_box_coordinates(subsystem):
    """IT-KIN-10: Floating-point box coordinates raise TypeError."""
    tracker, _, _ = subsystem
    det = BoundingBox2D(class_id=0, class_name="Car",
                        confidence=0.8, box=(10.5, 20.0, 30.0, 40.0))
    with pytest.raises(TypeError, match="box coordinates must be integers"):
        tracker.update([det])


def test_it_kin_11_inverted_box_coordinates(subsystem):
    """IT-KIN-11: Inverted box coordinates (x1 >= x2) raise ValueError."""
    tracker, _, _ = subsystem
    det = BoundingBox2D(class_id=0, class_name="Car",
                        confidence=0.8, box=(100, 20, 50, 80))
    with pytest.raises(ValueError, match="Invalid bounding box boundaries"):
        tracker.update([det])


def test_it_kin_12_out_of_bound_confidence(subsystem):
    """IT-KIN-12: Confidence score outside [0.0, 1.0] raises ValueError."""
    tracker, _, _ = subsystem
    det = BoundingBox2D(class_id=0, class_name="Car",
                        confidence=1.5, box=(10, 20, 50, 80))
    with pytest.raises(ValueError, match="Confidence score"):
        tracker.update([det])


# =====================================================================
# 3. Fallbacks (IT-KIN-13 to IT-KIN-17)
# =====================================================================

def test_it_kin_13_empty_detection_stream_graceful_pass(subsystem):
    """IT-KIN-13: Consecutive empty detections flow gracefully through depth and filter"""
    tracker, depth_estimator, relevance_filter = subsystem
    empty_frame = np.zeros((192, 640, 3), dtype=np.uint8)

    tracks = tracker.update([])
    depths, disp_map = depth_estimator.process_frame(
        tracks, empty_frame, empty_frame)
    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert tracks == []
    assert depths == {}
    assert states == []
    assert cipv is None
    assert disp_map.shape == (192, 640)


def test_it_kin_14_textureless_target_omits_depth_and_cipv(subsystem):
    """IT-KIN-14: Track over textureless region returns None depth and marked out of path"""
    tracker, depth_estimator, relevance_filter = subsystem
    det = create_detection(box=(280, 60, 340, 120), confidence=0.85)
    advance_tracker(tracker, [[det], [det]])
    tracks = tracker.update([det])

    # All values <= min_disparity
    disp_map = np.zeros((192, 640), dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(tracks, disp_map)
    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert depths == {}
    assert len(states) == 1
    assert states[0].z_m is None
    assert states[0].is_in_path is False
    assert cipv is None


def test_it_kin_15_ultra_long_operational_distance_filtered(subsystem):
    """IT-KIN-15: Target depth above max_depth (> 80.0m) is excluded from depth output and CIPV."""
    tracker, depth_estimator, relevance_filter = subsystem
    det = create_detection(box=(280, 60, 340, 120), confidence=0.85)
    advance_tracker(tracker, [[det], [det]])
    tracks = tracker.update([det])

    # Low disparity (1.0 px) -> Z = 200.0m > 80.0m
    disp_map = np.full((192, 640), 1.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(tracks, disp_map)
    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert depths == {}
    assert states[0].is_in_path is False
    assert cipv is None


def test_it_kin_16_track_loss_after_max_missed_frames(subsystem):
    """IT-KIN-16: Track is automatically purged after max_lost_frames, halting downstream processing."""
    tracker, depth_estimator, relevance_filter = subsystem
    det = create_detection(box=(280, 60, 340, 120), confidence=0.85)

    advance_tracker(tracker, [[det], [det]])

    # Miss 1, 2, 3 frames
    tracker.update([])
    tracker.update([])
    tracker.update([])

    # 4th missed frame exceeds max_lost_frames (3)
    tracks_f5 = tracker.update([])
    assert tracks_f5 == []

    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(tracks_f5, disp_map)
    states, cipv = relevance_filter.filter_vehicles(tracks_f5, depths)

    assert depths == {}
    assert states == []
    assert cipv is None


# =====================================================================
# 4. Corner Cases (IT-KIN-17 to IT-KIN-19)
# =====================================================================

def test_it_kin_17_partial_footprint_intrusion_meeting_metric_gate(subsystem):
    """IT-KIN-17: Large vehicle with overlap ratio (<20%) but intrusion >= 0.40m qualifies as in-path."""
    tracker, depth_estimator, relevance_filter = subsystem
    # At Z=20m, corridor is [-1.90, 1.90]m.
    # Metric span: x_min = 1.45m to x_max = 4.45m (width 3.0m).
    # Overlap = 1.90 - 1.45 = 0.45m -> ratio = 15% (<20%), but overlap_m = 0.45 >= 0.40m.
    u1 = int(round(312.89 + (1.45 * 370.42) / 20.0))
    u2 = int(round(312.89 + (4.45 * 370.42) / 20.0))
    det = create_detection(box=(u1, 50, u2, 120),
                           confidence=0.85, class_id=2, class_name="Truck")

    advance_tracker(tracker, [[det], [det]])
    tracks = tracker.update([det])

    disp_map = np.full((192, 640), 10.00134, dtype=np.float32)  # Z = 20.0m
    depths = depth_estimator.estimate_track_depths(tracks, disp_map)
    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert len(states) == 1
    assert states[0].is_in_path is True
    assert cipv is not None
    assert cipv.track_id == tracks[0].track_id


def test_it_kin_18_edge_clipped_partially_out_of_frame_box(subsystem):
    """IT-KIN-18: Tracked box extending past frame width is safely clamped by depth"""
    tracker, depth_estimator, relevance_filter = subsystem
    det = create_detection(box=(580, 50, 638, 120), confidence=0.85)
    advance_tracker(tracker, [[det], [det]])
    tracks = tracker.update([det])

    # Re-instantiate frozen TrackedVehicle with clamped/edge-crossing box
    tracks[0] = TrackedVehicle(
        track_id=tracks[0].track_id,
        class_id=tracks[0].class_id,
        class_name=tracks[0].class_name,
        confidence=tracks[0].confidence,
        box=(580, 50, 680, 120),
        is_confirmed=tracks[0].is_confirmed,
    )

    disp_map = np.full((192, 640), 10.0, dtype=np.float32)
    depths = depth_estimator.estimate_track_depths(tracks, disp_map)
    states, cipv = relevance_filter.filter_vehicles(tracks, depths)

    assert tracks[0].track_id in depths
    assert len(states) == 1
    assert states[0].is_in_path is False
    assert cipv is None


def test_it_kin_19_tracker_reset_lifecycle(subsystem):
    """IT-KIN-19: Tracker reset clears state and restarts monotonic track ID counter cleanly."""
    tracker, depth_estimator, relevance_filter = subsystem
    tracker.reset()
    det = create_detection(box=(280, 60, 340, 120), confidence=0.85)

    advance_tracker(tracker, [[det], [det]])
    t1 = tracker.update([det])
    assert t1[0].track_id == 1

    tracker.reset()

    advance_tracker(tracker, [[det], [det]])
    t2 = tracker.update([det])
    assert t2[0].track_id == 1
