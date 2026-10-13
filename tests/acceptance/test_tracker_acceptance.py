"""
Acceptance Test Suite for Vehicle Tracking Module (ByteVehicleTracker).

"""

from pathlib import Path
import numpy as np
import pytest

from src.core.dto import BoundingBox2D, TrackedVehicle
from src.perception.tracker import ByteVehicleTracker, TrackState
from tests.data.fixtures.tracker_test_fixture_loader import TrackerScenarioLoader

FIXTURES_DIR = Path("tests/data/fixtures/tracker_scenarios")


@pytest.fixture
def tracker() -> ByteVehicleTracker:
    """Provides a calibrated ByteVehicleTracker matching operational specification."""
    trk = ByteVehicleTracker(
        high_thresh=0.45,
        low_thresh=0.15,
        match_thresh=0.70,
        max_lost_frames=15,
        min_confirm_hits=2,
    )
    trk.reset()
    return trk


# =====================================================================
# Acceptance Tests (AT-TRK-01 to AT-TRK-12)
# =====================================================================

def test_at_trk_01_fleeting_false_positive_filtering(tracker):
    """
    AT-TRK-01 (AC: False-Positive Filtering, Flow A1):
    Verifies that a high-confidence 1-frame transient detection is never emitted
    as a confirmed track and is immediately pruned when missing on frame 2.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_02_fleeting_fp.json")
    frames = scenario["frames"]

    # Frame 0: High-confidence detection appears
    out_f0 = tracker.update(frames[0])
    assert len(
        out_f0) == 0, "Tentative detection must not be emitted to downstream modules"
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].state == TrackState.TENTATIVE
    assert tracker.tracks[0].track_id == -1

    # Frame 1: Detection disappears
    out_f1 = tracker.update(frames[1])
    assert len(out_f1) == 0
    assert len(
        tracker.tracks) == 0, "Fleeting false positive must be purged immediately on frame 1"

    # Frame 2: Still empty
    out_f2 = tracker.update(frames[2])
    assert len(out_f2) == 0
    assert len(tracker.tracks) == 0


def test_at_trk_02_consecutive_hit_confirmation_and_identity_stability(tracker):
    """
    AT-TRK-02 (AC: Consecutive Hit Confirmation & Unique ID, Main Flow):
    Verifies that a persistent vehicle is confirmed on consecutive hit (frame 1)
    and maintains its exact ID with 0 identity switches across the trajectory.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_01_lead_tracking.json")
    frames = scenario["frames"]
    gt = scenario["ground_truth"]

    observed_ids = set()

    for idx in range(len(frames)):
        active = tracker.update(frames[idx])
        if idx == 0:
            assert len(active) == 0, "Frame 0 (hit 1) must be tentative"
        else:
            assert len(active) == 1, f"Frame {idx} must emit confirmed track"
            trk = active[0]
            assert trk.track_id == gt["expected_track_id"]
            assert trk.is_confirmed is True
            observed_ids.add(trk.track_id)

    assert len(
        observed_ids) == gt["total_unique_ids"], "Exactly 1 unique ID must be maintained"


def test_at_trk_03_kalman_trajectory_smoothing(tracker):
    """
    AT-TRK-03 (AC: Trajectory Stabilization):
    Verifies that the Kalman state filter dampens measurement noise jitter
    along a tracked vehicle trajectory.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_01_lead_tracking.json")
    frames = scenario["frames"]

    nominal_centers = [280 + i * 3 + 30 for i in range(len(frames))]
    measured_centers = []
    tracked_centers = []

    for idx in range(len(frames)):
        det = frames[idx][0]
        m_center = (det.box[0] + det.box[2]) / 2.0
        measured_centers.append(m_center)

        active = tracker.update(frames[idx])
        if active:
            t_box = active[0].box
            t_center = (t_box[0] + t_box[2]) / 2.0
            tracked_centers.append(t_center)

    # Calculate residual error variance against ideal smooth progression
    measured_variance = np.var(
        np.array(measured_centers[1:]) - np.array(nominal_centers[1:]))
    tracked_variance = np.var(
        np.array(tracked_centers) - np.array(nominal_centers[1:]))

    assert tracked_variance < measured_variance, (
        f"Kalman tracking must smooth sensor jitter: tracked variance ({tracked_variance:.2f}) "
        f"must be lower than raw measured variance ({measured_variance:.2f})"
    )


def test_at_trk_04_multi_vehicle_parallel_tracking_no_id_switching(tracker):
    """
    AT-TRK-04 (AC: Unique ID & Zero Identity Switching):
    Verifies that multiple vehicles in parallel lanes are tracked concurrently
    without identity swapping or cross-association corruption.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_04_parallel_multi_vehicle.json")
    frames = scenario["frames"]

    track_id_by_class = {}

    for idx in range(len(frames)):
        active = tracker.update(frames[idx])
        if idx == 0:
            assert len(active) == 0  # Both tentative
            continue

        assert len(
            active) == 2, f"Frame {idx} must track both vehicles concurrently"
        current_map = {t.class_name: t.track_id for t in active}

        if not track_id_by_class:
            track_id_by_class = current_map
            assert track_id_by_class["Car"] != track_id_by_class["Truck"]
        else:
            assert current_map["Car"] == track_id_by_class["Car"]
            assert current_map["Truck"] == track_id_by_class["Truck"]


def test_at_trk_05_obstruction_dropout_and_identity_restoration(tracker):
    """
    AT-TRK-05 (AC: Visual Obstruction Retention & Reappearance, Flow A2 & A3):
    Verifies that a track survives a 15-frame detection dropout in LOST state
    and restores its original unique ID upon reappearance at frame 17.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_03_occlusion_dropout.json")
    frames = scenario["frames"]

    # Frame 0 & 1: Confirm track
    tracker.update(frames[0])
    t1 = tracker.update(frames[1])
    assert len(t1) == 1
    target_id = t1[0].track_id

    # Frames 2 to 16: Complete dropout for 15 frames (1.5s)
    for f_idx in range(2, 17):
        active = tracker.update(frames[f_idx])
        assert len(
            active) == 0, f"Frame {f_idx}: No active targets should be emitted during dropout"
        assert len(tracker.tracks) == 1, "Track must remain in internal memory"
        assert tracker.tracks[0].state == TrackState.LOST
        assert tracker.tracks[0].track_id == target_id

    # Frame 17: Vehicle reappears
    reappeared = tracker.update(frames[17])
    assert len(reappeared) == 1, "Vehicle must be re-identified upon reappearance"
    assert reappeared[0].track_id == target_id
    assert reappeared[0].is_confirmed is True


def test_at_trk_06_permanent_departure_purges_phantom_track(tracker):
    """
    AT-TRK-06 (AC: Permanent Exit / Purging Ghost Tracks, Flow A4):
    Verifies that an unassociated track is permanently terminated after
    exceeding max_lost_frames (15 frames).
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_03_occlusion_dropout.json")
    frames = scenario["frames"]

    # Confirm track
    tracker.update(frames[0])
    tracker.update(frames[1])

    # Miss 15 frames (at threshold limit)
    for _ in range(15):
        tracker.update([])
    assert len(tracker.tracks) == 1

    # 16th missed frame exceeds max_lost_frames
    tracker.update([])
    assert len(
        tracker.tracks) == 0, "Track exceeding 15 missed frames must be purged completely"


def test_at_trk_07_glare_confidence_degradation_recovery(tracker):
    """
    AT-TRK-07 (AC: Degraded Confidence Continuity, Flow 5):
    Verifies that ByteTrack Stage 2 association maintains track continuity
    when detection confidence drops to 0.25 due to optical glare or blur.
    """
    scenario = TrackerScenarioLoader.load(
        FIXTURES_DIR / "scenario_05_confidence_degradation.json")
    frames = scenario["frames"]
    gt = scenario["ground_truth"]

    # Frames 0 & 1: Confirmed at high confidence
    tracker.update(frames[0])
    t1 = tracker.update(frames[1])
    assert t1[0].track_id == gt["expected_preserved_id"]

    # Frames 2 & 3: Degraded detection confidence (0.25 and 0.28)
    for deg_idx in [2, 3]:
        active = tracker.update(frames[deg_idx])
        assert len(
            active) == 1, f"Frame {deg_idx}: Track must not drop during Stage 2 association"
        assert active[0].track_id == gt["expected_preserved_id"]
        assert active[0].confidence == pytest.approx(
            frames[deg_idx][0].confidence, abs=1e-3)

    # Frame 4: Returns to high confidence
    out_f4 = tracker.update(frames[4])
    assert len(out_f4) == 1
    assert out_f4[0].track_id == gt["expected_preserved_id"]


def test_at_trk_08_sub_threshold_noise_rejection(tracker):
    """
    AT-TRK-08 (AC: Low Threshold Noise Filtering):
    Verifies that detections below low threshold (< 0.15) are ignored.
    """
    det_sub = BoundingBox2D(class_id=0, class_name="Car",
                            confidence=0.12, box=(200, 50, 260, 110))
    out = tracker.update([det_sub])
    assert len(out) == 0
    assert len(
        tracker.tracks) == 0, "Sub-threshold detections (< 0.15) must be discarded"


def test_at_trk_09_consecutive_empty_frame_stability(tracker):
    """
    AT-TRK-09 (AC: Empty Frame Stability, Flow A1):
    Verifies that the tracker handles streams of empty detection frames smoothly.
    """
    for _ in range(10):
        out = tracker.update([])
        assert out == []
    assert tracker.frame_count == 10


def test_at_trk_10_dto_contract_compliance(tracker):
    """
    AT-TRK-10 (AC: Clean Downstream Deliverables):
    Verifies that confirmed tracks conform strictly to TrackedVehicle DTO schema.
    """
    det = BoundingBox2D(class_id=1, class_name="Van",
                        confidence=0.91, box=(220, 60, 290, 130))
    tracker.update([det])
    active = tracker.update([det])
    assert len(active) == 1
    trk = active[0]

    assert isinstance(trk, TrackedVehicle)
    assert trk.track_id == 1
    assert trk.class_id == 1
    assert trk.class_name == "Van"
    assert trk.confidence == pytest.approx(0.91, abs=1e-3)
    assert trk.box == (220, 60, 290, 130)
    assert trk.is_confirmed is True


def test_at_trk_11_input_validation_error_handling(tracker):
    """
    AT-TRK-11 (AC: Input Validation Exception Flow E1):
    Verifies that tracker raises TypeError and ValueError on malformed payloads.
    """
    with pytest.raises(TypeError, match="Detections payload must be a list"):
        tracker.update("invalid")

    with pytest.raises(TypeError, match="must be a BoundingBox2D instance"):
        tracker.update([{"box": (10, 20, 30, 40)}])

    with pytest.raises(ValueError, match="malformed box tuple"):
        tracker.update([BoundingBox2D(0, "Car", 0.8, (10, 20, 30))])

    with pytest.raises(TypeError, match="box coordinates must be integers"):
        tracker.update(
            [BoundingBox2D(0, "Car", 0.8, (10.5, 20.0, 30.0, 40.0))])

    with pytest.raises(ValueError, match="Invalid bounding box boundaries"):
        tracker.update([BoundingBox2D(0, "Car", 0.8, (100, 20, 50, 80))])

    with pytest.raises(ValueError, match="Confidence score"):
        tracker.update([BoundingBox2D(0, "Car", 1.5, (10, 20, 50, 80))])


def test_at_trk_12_tracker_reset_lifecycle(tracker):
    """
    AT-TRK-12 (AC: State Initialization & Monotonic Sequence):
    Verifies that tracker.reset() clears all state and restarts IDs at 1.
    """
    det = BoundingBox2D(0, "Car", 0.85, (200, 60, 260, 120))
    tracker.update([det])
    t1 = tracker.update([det])
    assert t1[0].track_id == 1

    tracker.reset()
    assert len(tracker.tracks) == 0
    assert tracker.frame_count == 0

    tracker.update([det])
    t2 = tracker.update([det])
    assert t2[0].track_id == 1
