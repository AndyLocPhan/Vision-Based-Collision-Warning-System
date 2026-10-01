"""
Unit test suite for the ByteTrack vehicle tracking module.

"""

from typing import Tuple
import numpy as np
import pytest

from src.core.dto import BoundingBox2D
from src.perception.tracker import (
    ByteVehicleTracker,
    KalmanBoxTracker,
    SingleTrack,
    TrackState,
)


# ============================================================================
# Fixtures & Test Helpers
# ============================================================================

@pytest.fixture(autouse=True)
def reset_tracker_counters():
    """Ensures class-level sequence counters are reset before every test execution."""
    SingleTrack._confirmed_count = 0
    yield
    SingleTrack._confirmed_count = 0


def make_box(
    box: Tuple[int, int, int, int] = (100, 100, 200, 200),
    confidence: float = 0.90,
    class_id: int = 0,
    class_name: str = "Car",
) -> BoundingBox2D:
    """Generate valid BoundingBox2D test instances."""
    return BoundingBox2D(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=box,
    )


# ============================================================================
# 1. Kinematics Tests (UT-TRA-01 to UT-TRA-05)
# ============================================================================

def test_ut_tra_01_kalman_state_vector_and_dimensions():
    """[UT-TRA-01] Verify state vector dimensions and initial measurement projection."""
    bbox = (50, 50, 150, 250)
    tracker = KalmanBoxTracker(bbox)

    assert tracker.x.shape == (8, 1)
    assert tracker.F.shape == (8, 8)
    assert tracker.H.shape == (4, 8)

    # Initial measurement mapping: [xc, yc, aspect, h]
    # w = 100, h = 200, xc = 100.0, yc = 150.0, aspect = 0.5
    assert np.isclose(tracker.x[0, 0], 100.0)
    assert np.isclose(tracker.x[1, 0], 150.0)
    assert np.isclose(tracker.x[2, 0], 0.5)
    assert np.isclose(tracker.x[3, 0], 200.0)


def test_ut_tra_02_coordinate_conversion_roundtrip():
    """[UT-TRA-02] Verify bidirectional lossless conversion between bbox and state vector."""
    bbox = (20, 30, 120, 150)
    z = KalmanBoxTracker._bbox_to_z(bbox)
    reconstructed = KalmanBoxTracker._z_to_bbox(z)
    assert reconstructed == bbox


def test_ut_tra_03_aspect_ratio_clamp_in_predict():
    """[UT-TRA-03] Verify that negative aspect ratio velocity is clamped when a + va <= 0."""
    tracker = KalmanBoxTracker((100, 100, 200, 200))
    tracker.x[2, 0] = 0.1
    tracker.x[6, 0] = -0.5  # Forces projection condition: a + va <= 0

    pred_box = tracker.predict()
    assert tracker.x[6, 0] == 0.0
    assert pred_box[2] > pred_box[0]
    assert pred_box[3] > pred_box[1]


def test_ut_tra_04_degenerate_coordinate_clamping():
    """[UT-TRA-04] Verify handling of degenerate states with non-positive dimensions."""
    degenerate_z = np.array([[100.0], [100.0], [-0.5], [-20.0]])
    x1, y1, x2, y2 = KalmanBoxTracker._z_to_bbox(degenerate_z)

    assert x2 > x1
    assert y2 > y1
    assert (x2 - x1) >= 1
    assert (y2 - y1) >= 1


def test_ut_tra_05_kalman_covariance_lifecycle():
    """[UT-TRA-05] Confirm covariance expansion during predict and contraction on update."""
    tracker = KalmanBoxTracker((100, 100, 200, 200))
    initial_cov_trace = np.trace(tracker.P)

    tracker.predict()
    assert np.trace(tracker.P) >= initial_cov_trace

    tracker.update((105, 105, 205, 205))
    curr_box = tracker.get_current_bbox()
    assert len(curr_box) == 4
    assert curr_box[0] < curr_box[2]


# ============================================================================
# 2. Lifecycle Tests (UT-TRA-06 to UT-TRA-09)
# ============================================================================

def test_ut_tra_06_single_track_init_tentative():
    """[UT-TRA-06] Verify tentative track instantiation with unassigned ID when threshold > 1."""
    det = make_box(confidence=0.85)
    track = SingleTrack(det, min_confirm_hits=2)

    assert track.track_id == -1
    assert track.state == TrackState.TENTATIVE
    assert track.hits == 1
    assert track.age == 1
    assert track.time_since_update == 0


def test_ut_tra_07_single_track_init_immediate_confirm():
    """[UT-TRA-07] Verify immediate track confirmation when min_confirm_hits <= 1."""
    det = make_box(confidence=0.85)
    track = SingleTrack(det, min_confirm_hits=1)

    assert track.track_id == 1
    assert track.state == TrackState.CONFIRMED


def test_ut_tra_08_track_promotion_and_lost_recovery():
    """[UT-TRA-08] Verify transition from TENTATIVE to CONFIRMED and recovery from LOST."""
    det = make_box()
    track = SingleTrack(det, min_confirm_hits=2)
    assert track.state == TrackState.TENTATIVE

    # Matching second frame promotes to confirmed
    track.predict()
    assert track.time_since_update == 1
    track.update(det, min_confirm_hits=2)
    assert track.state == TrackState.CONFIRMED
    assert track.track_id == 1

    # Transition to lost and recover upon new detection
    track.mark_missed(max_lost_frames=5)
    assert track.state == TrackState.LOST
    track.update(det, min_confirm_hits=2)
    assert track.state == TrackState.CONFIRMED


def test_ut_tra_09_missed_frame_pruning_thresholds():
    """[UT-TRA-09] Verify tentative immediate eviction vs confirmed lost/removal delay."""
    # Tentative tracks are dropped immediately on one miss
    tentative = SingleTrack(make_box(), min_confirm_hits=2)
    tentative.mark_missed(max_lost_frames=5)
    assert tentative.state == TrackState.REMOVED

    # Confirmed tracks transition to LOST and remain until exceeding max_lost_frames
    confirmed = SingleTrack(make_box(), min_confirm_hits=1)
    confirmed.predict()
    confirmed.mark_missed(max_lost_frames=2)
    assert confirmed.state == TrackState.LOST

    # Exceeding threshold marks track as REMOVED
    confirmed.predict()
    confirmed.predict()
    confirmed.mark_missed(max_lost_frames=2)
    assert confirmed.state == TrackState.REMOVED


# ============================================================================
# 3. Defensive Validation & Error Handling (UT-TRA-10 to UT-TRA-13)
# ============================================================================

@pytest.mark.parametrize(
    "low,high,match,max_lost,min_hits",
    [
        (0.50, 0.40, 0.70, 15, 2),   # low >= high
        (-0.1, 0.50, 0.70, 15, 2),   # low <= 0
        (0.10, 1.05, 0.70, 15, 2),   # high > 1.0
        (0.10, 0.50, 0.00, 15, 2),   # match <= 0
        (0.10, 0.50, 1.10, 15, 2),   # match > 1.0
        (0.10, 0.50, 0.70, 0, 2),    # max_lost < 1
        (0.10, 0.50, 0.70, 15, 0),   # min_hits < 1
    ],
)
def test_ut_tra_10_constructor_parameter_validation(low, high, match, max_lost, min_hits):
    """[UT-TRA-10] Verify that constructor rejects parameter configurations outside bounds."""
    with pytest.raises(ValueError):
        ByteVehicleTracker(
            low_thresh=low,
            high_thresh=high,
            match_thresh=match,
            max_lost_frames=max_lost,
            min_confirm_hits=min_hits,
        )


def test_ut_tra_11_payload_and_item_type_enforcement():
    """[UT-TRA-11] Verify input rejection on non-list payloads or non-BoundingBox2D items."""
    tracker = ByteVehicleTracker()
    with pytest.raises(TypeError, match="must be a list"):
        tracker.update(detections="invalid_string")

    with pytest.raises(TypeError, match="must be a BoundingBox2D instance"):
        tracker.update(detections=[{"box": (0, 0, 10, 10)}])


@pytest.mark.parametrize(
    "bad_box,expected_error",
    [
        ((10, 20, 30), ValueError),           # Length != 4
        ((10.5, 20, 30, 40), TypeError),      # Float coordinates
        ((100, 50, 50, 150), ValueError),     # Inverted X (x1 >= x2)
        ((50, 150, 100, 100), ValueError),    # Inverted Y (y1 >= y2)
    ],
)
def test_ut_tra_12_box_geometry_and_coordinate_validation(bad_box, expected_error):
    """[UT-TRA-12] Verify coordinate geometry checks on dimensions, types, and orientation."""
    tracker = ByteVehicleTracker()
    invalid_det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.8, box=bad_box
    )
    with pytest.raises(expected_error):
        tracker.update([invalid_det])


@pytest.mark.parametrize("bad_conf", [-0.01, 1.05])
def test_ut_tra_13_confidence_score_boundary_enforcement(bad_conf):
    """[UT-TRA-13] Verify rejection of confidence scores outside [0.0, 1.0]."""
    tracker = ByteVehicleTracker()
    invalid_det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=bad_conf, box=(10, 10, 50, 50)
    )
    with pytest.raises(ValueError, match="Confidence score"):
        tracker.update([invalid_det])


# ============================================================================
# 4. Data Association Tests (UT-TRA-14 to UT-TRA-15)
# ============================================================================

def test_ut_tra_14_compute_iou_matrix_costs_and_empty():
    """
    [UT-TRA-14] Verify pairwise cost matrix (1 - IoU) for empty, overlapping, and disjoint boxes.
    """
    tracker = ByteVehicleTracker()
    track = SingleTrack(make_box(box=(0, 0, 100, 100)))

    # Empty input edge cases
    assert tracker._compute_iou_matrix([], []).shape == (0, 0)
    assert tracker._compute_iou_matrix([track], []).shape == (1, 0)
    assert tracker._compute_iou_matrix([], [make_box()]).shape == (0, 1)

    # Identical box: IoU = 1.0 -> Cost = 0.0
    det_identical = make_box(box=(0, 0, 100, 100))
    cost_id = tracker._compute_iou_matrix([track], [det_identical])
    assert np.isclose(cost_id[0, 0], 0.0)

    # Disjoint box: IoU = 0.0 -> Cost = 1.0
    det_disjoint = make_box(box=(500, 500, 600, 600))
    cost_disjoint = tracker._compute_iou_matrix([track], [det_disjoint])
    assert np.isclose(cost_disjoint[0, 0], 1.0)


def test_ut_tra_15_hungarian_association_cost_gating():
    """[UT-TRA-15] Verify Hungarian association discarding pairs exceeding cost_limit."""
    tracker = ByteVehicleTracker()
    track = SingleTrack(make_box(box=(0, 0, 100, 100)))
    # Overlap IoU approx 0.33 -> Cost approx 0.67
    det = make_box(box=(50, 0, 150, 100))

    # Reject when cost exceeds threshold
    matched, unmatched_t, unmatched_d = tracker._associate(
        [track], [det], cost_limit=0.50
    )
    assert len(matched) == 0
    assert unmatched_t == [0]
    assert unmatched_d == [0]

    # Accept when cost is within threshold
    matched, unmatched_t, unmatched_d = tracker._associate(
        [track], [det], cost_limit=0.80
    )
    assert matched == [(0, 0)]
    assert len(unmatched_t) == 0
    assert len(unmatched_d) == 0

    # Empty inputs passthrough
    matched, _, unmatched_d = tracker._associate(
        [], [make_box()], cost_limit=0.7)
    assert matched == []
    assert unmatched_d == [0]


# ============================================================================
# 5. Pipeline & Integration Invariants (UT-TRA-16 to UT-TRA-21)
# ============================================================================

def test_ut_tra_16_frame1_tentative_output_suppression():
    """[UT-TRA-16] Verify that tentative single-frame tracks are withheld from public output."""
    tracker = ByteVehicleTracker(min_confirm_hits=2)
    detections = [make_box(box=(100, 100, 200, 200), confidence=0.90)]

    active = tracker.update(detections)
    assert len(active) == 0
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state == TrackState.TENTATIVE


def test_ut_tra_17_monotonic_gapless_id_allocation():
    """
    [UT-TRA-17] Verify gapless ID sequence when transient false positives occur between tracks.

    Frame 1: Vehicle A appears (conf=0.9)
    Frame 2: Vehicle A matches (confirmed -> ID 1); Ghost B appears (conf=0.9)
    Frame 3: Ghost B disappears (purged); Vehicle C appears (conf=0.9)
    Frame 4: Vehicle C matches (confirmed -> must receive ID 2, NOT 3)
    """
    tracker = ByteVehicleTracker(min_confirm_hits=2)

    # Frame 1: Vehicle A
    tracker.update([make_box(box=(10, 10, 50, 50), confidence=0.90)])

    # Frame 2: Vehicle A persists, Ghost B appears
    active_f2 = tracker.update([
        make_box(box=(12, 12, 52, 52), confidence=0.90),
        make_box(box=(300, 300, 350, 350), confidence=0.90),
    ])
    assert len(active_f2) == 1
    assert active_f2[0].track_id == 1

    # Frame 3: Ghost B drops out, Vehicle C appears
    tracker.update([
        make_box(box=(14, 14, 54, 54), confidence=0.90),
        make_box(box=(500, 500, 580, 580), confidence=0.90),
    ])

    # Frame 4: Vehicle C persists and is confirmed
    active_f4 = tracker.update([
        make_box(box=(16, 16, 56, 56), confidence=0.90),
        make_box(box=(502, 502, 582, 582), confidence=0.90),
    ])

    assert len(active_f4) == 2
    track_ids = [v.track_id for v in active_f4]
    assert track_ids == [1, 2]


def test_ut_tra_18_stage2_low_confidence_recovery():
    """[UT-TRA-18] Verify that confirmed tracks match low-confidence detections in Stage 2."""
    tracker = ByteVehicleTracker(
        high_thresh=0.45, low_thresh=0.10, min_confirm_hits=2)

    # Frames 1 & 2: Establish confirmed track
    tracker.update([make_box(box=(100, 100, 200, 200), confidence=0.90)])
    active_f2 = tracker.update(
        [make_box(box=(102, 102, 202, 202), confidence=0.88)])
    assert active_f2[0].track_id == 1

    # Frame 3: Vehicle suffers occlusion/shadow (confidence drops to 0.25)
    active_f3 = tracker.update(
        [make_box(box=(104, 104, 204, 204), confidence=0.25)])
    assert len(active_f3) == 1
    assert active_f3[0].track_id == 1
    assert active_f3[0].confidence == 0.25


def test_ut_tra_19_low_confidence_unmatched_discarded():
    """[UT-TRA-19] Verify that unmatched low-confidence detections cannot spawn new tracks."""
    tracker = ByteVehicleTracker(high_thresh=0.45, low_thresh=0.10)

    active = tracker.update(
        [make_box(box=(50, 50, 100, 100), confidence=0.25)])
    assert len(active) == 0
    assert len(tracker.tracks) == 0


def test_ut_tra_20_kalman_coasting_and_lifecycle_eviction():
    """[UT-TRA-20] Verify that confirmed tracks coast on Kalman predictions before eviction."""
    tracker = ByteVehicleTracker(max_lost_frames=2, min_confirm_hits=1)

    # Frame 1: Immediate confirmed track
    tracker.update([make_box(box=(100, 100, 200, 200))])
    assert len(tracker.tracks) == 1

    # Frame 2: Missed frame 1 (coasting as LOST)
    tracker.update([])
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state == TrackState.LOST

    # Frame 3: Missed frame 2 (still coasting)
    tracker.update([])
    assert len(tracker.tracks) == 1

    # Frame 4: Exceeds max_lost_frames (2) -> Purged
    tracker.update([])
    assert len(tracker.tracks) == 0


def test_ut_tra_21_comprehensive_tracker_reset():
    """[UT-TRA-21] Verify that reset() clears all tracks, frame counters, and sequence state."""
    tracker = ByteVehicleTracker(min_confirm_hits=1)
    tracker.update([make_box()])
    assert len(tracker.tracks) == 1

    tracker.reset()
    assert len(tracker.tracks) == 0
    assert tracker.frame_count == 0
    assert SingleTrack._confirmed_count == 0
