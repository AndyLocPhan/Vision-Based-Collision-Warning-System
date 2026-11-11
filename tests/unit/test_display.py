"""
Unit Test Suite for VFCWS Visual Display Subsystem.

"""

from typing import List, Tuple
import numpy as np
import pytest

from src.core.dto import (
    KinematicsData,
    RiskLevel,
    TrackedVehicle,
    VehicleSpatialState,
    WarningEvent,
    WarningLevel,
)
from src.display.display import (
    StereoDisplay,
    draw_epipolar_lines,
    draw_tracked_vehicles,
    render_stereo_display,
    render_telemetry_panel,
    render_warning_banner_strip,
    WARNING_PALETTE,
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def dummy_stereo_frames() -> Tuple[np.ndarray, np.ndarray]:
    """Generates synthetic stereo image pairs matching KITTI reference dimensions."""
    h, w = 375, 1242
    left = np.full((h, w, 3), 40, dtype=np.uint8)
    right = np.full((h, w, 3), 40, dtype=np.uint8)
    return left, right


@pytest.fixture
def dummy_tracks() -> List[TrackedVehicle]:
    """Generates synthetic multi-class vehicle tracking records."""
    return [
        TrackedVehicle(track_id=1, class_id="0", class_name="Car",
                       box=(100, 150, 260, 280), confidence=0.88),
        TrackedVehicle(track_id=2, class_id="1", class_name="Truck",
                       box=(400, 120, 620, 310), confidence=0.92),
        TrackedVehicle(track_id=3, class_id="2", class_name="Van",
                       box=(700, 160, 840, 270), confidence=0.81),
    ]


@pytest.fixture
def dummy_cipv_state() -> VehicleSpatialState:
    """Generates an active CIPV spatial state."""
    return VehicleSpatialState(
        track_id=1,
        class_name="Car",
        box=(100, 150, 260, 280),
        x_m=0.35,
        z_m=24.5,
        is_in_path=True,
        is_cipv=True,
    )


@pytest.fixture
def dummy_cipv_kinematics() -> KinematicsData:
    """Generates complete kinematic motion derivatives for the CIPV."""
    return KinematicsData(
        track_id=1,
        distance_z=24.5,
        v_rel=-3.2,
        ttc=7.65,
        v_rel_x=0.18,
        timestamp=100.50,
    )


@pytest.fixture
def dummy_warning_event() -> WarningEvent:
    """Generates an active CAUTION warning event."""
    return WarningEvent(
        timestamp=100.50,
        track_id=1,
        warning_level=WarningLevel.CAUTION,
        source_risk=RiskLevel.LOW,
        distance_z_m=24.5,
        ttc_seconds=7.65,
        is_active=True,
    )


# -----------------------------------------------------------------------------
# Unit Tests (UT-DSP-01 through UT-DSP-08)
# -----------------------------------------------------------------------------

def test_UT_DSP_01_draw_epipolar_lines_preserves_shape_and_dtype(
    dummy_stereo_frames: Tuple[np.ndarray, np.ndarray]
) -> None:
    """UT-DSP-01: Verifies epipolar scanline overlay preserves image shape, dtype, and array immutability."""
    left, _ = dummy_stereo_frames
    original_copy = left.copy()

    annotated = draw_epipolar_lines(left, line_interval=24, color=(0, 255, 0))

    assert annotated.shape == left.shape
    assert annotated.dtype == np.uint8

    assert np.array_equal(
        left, original_copy), "Source frame must not be mutated"


def test_UT_DSP_02_draw_tracked_vehicles_nominal_and_empty(
    dummy_stereo_frames: Tuple[np.ndarray, np.ndarray], dummy_tracks: List[TrackedVehicle]
) -> None:
    """UT-DSP-02: Verifies bounding box rendering handles empty track lists"""
    left, _ = dummy_stereo_frames

    # Test empty tracking list
    empty_result = draw_tracked_vehicles(
        left, tracks=[], in_path_track_ids=set())
    assert empty_result.shape == left.shape
    assert np.array_equal(empty_result, left)

    # Test active targets with in-path vehicle subset
    annotated = draw_tracked_vehicles(
        left, tracks=dummy_tracks, in_path_track_ids={1})
    assert annotated.shape == left.shape
    assert annotated.dtype == np.uint8
    assert not np.array_equal(annotated, left)


def test_UT_DSP_03_render_telemetry_panel_dimensions_and_structure(
    dummy_tracks: List[TrackedVehicle],
    dummy_cipv_state: VehicleSpatialState,
    dummy_cipv_kinematics: KinematicsData,
    dummy_warning_event: WarningEvent,
) -> None:
    """UT-DSP-03: Verifies fixed dashboard telemetry panel height (126 px) and horizontal dual-feed width."""
    panel_w = 2484
    panel_h = 126
    track_depths = {1: 24.5, 2: 45.2, 3: 58.0}

    panel = render_telemetry_panel(
        panel_width=panel_w,
        tracks=dummy_tracks,
        track_depths=track_depths,
        cipv=dummy_cipv_state,
        cipv_kinematics=dummy_cipv_kinematics,
        warning_event=dummy_warning_event,
        panel_height=panel_h,
    )

    assert panel.shape == (126, 2484, 3)
    assert panel.dtype == np.uint8

    # CIPV card anchored on left (x=14 to x=290, y=10 to 88)
    cipv_card_roi = panel[10:88, 14:290]
    assert np.any(
        cipv_card_roi > 0), "CIPV card region (x=14 to 290) must contain rendered telemetry"

    # Secondary cards rendered to the right of divider (x >= 296)
    secondary_cards_roi = panel[10:88, 296:1000]
    assert np.any(secondary_cards_roi >
                  0), "Secondary targets must render to the right of the divider (x >= 296)"


def test_UT_DSP_04_render_telemetry_panel_clear_corridor_null_cipv(
    dummy_tracks: List[TrackedVehicle]
) -> None:
    """UT-DSP-04: Verifies null safety when no CIPV is present in the travel corridor."""
    panel_w = 2484
    panel = render_telemetry_panel(
        panel_width=panel_w,
        tracks=dummy_tracks,
        track_depths={2: 45.0, 3: 60.0},
        cipv=None,
        cipv_kinematics=None,
        warning_event=None,
        panel_height=126,
    )

    assert panel.shape == (126, panel_w, 3)
    assert panel.dtype == np.uint8


def test_UT_DSP_05_render_telemetry_panel_partial_kinematics_none_safety(
    dummy_cipv_state: VehicleSpatialState
) -> None:
    """UT-DSP-05: Verifies string formatting does not raise exceptions when kinematics derivatives are None."""
    partial_kinematics = KinematicsData(
        track_id=1,
        distance_z=24.5,
        v_rel=None,
        ttc=None,
        v_rel_x=None,
        timestamp=100.0,
    )

    try:
        panel_placeholders = render_telemetry_panel(
            panel_width=2484,
            tracks=[],
            track_depths={},
            cipv=dummy_cipv_state,
            cipv_kinematics=partial_kinematics,
            warning_event=None,
            panel_height=126,
        )
    except TypeError as e:
        pytest.fail(
            f"render_telemetry_panel raised TypeError on None kinematics: {e}")

    # 2. Dimensions invariant
    assert panel_placeholders.shape == (126, 2484, 3)
    assert panel_placeholders.dtype == np.uint8

    # 3. CIPV card contains rendered content
    cipv_roi_placeholders = panel_placeholders[10:88, 14:290]
    assert np.any(cipv_roi_placeholders >
                  0), "CIPV region must render placeholder content"


@pytest.mark.parametrize("level", [
    WarningLevel.NONE,
    WarningLevel.CAUTION,
    WarningLevel.WARNING,
    WarningLevel.CRITICAL,
])
def test_UT_DSP_06_warning_banner_strip_all_levels(level: WarningLevel) -> None:
    """UT-DSP-06: Verifies dedicated warning banner renders distinct color palettes across all four warning levels."""
    panel_w = 2484
    panel_h = 126
    canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)

    x1, y1 = 14, 93
    x2, y2 = panel_w - 14, 121

    event = WarningEvent(
        timestamp=100.0,
        track_id=1 if level != WarningLevel.NONE else None,
        warning_level=level,
        source_risk=RiskLevel.HIGH if level == WarningLevel.CRITICAL else RiskLevel.LOW,
        distance_z_m=18.2 if level != WarningLevel.NONE else None,
        ttc_seconds=2.4 if level != WarningLevel.NONE else None,
        is_active=(level != WarningLevel.NONE),
    )

    render_warning_banner_strip(
        panel=canvas,
        warning_event=event,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )

    assert canvas.shape == (panel_h, panel_w, 3)

    # Sample an interior background pixel (offset from outer border and text start)
    sampled_bg_bgr = tuple(canvas[y1 + 4, x1 + 4])
    expected_bg_bgr = WARNING_PALETTE[level]["color"]

    assert sampled_bg_bgr == expected_bg_bgr, (
        f"Banner for {level.name} rendered incorrect background color: "
        f"got {sampled_bg_bgr}, expected {expected_bg_bgr}"
    )


def test_UT_DSP_07_render_stereo_display_full_stack_invariant(
    dummy_stereo_frames: Tuple[np.ndarray, np.ndarray],
    dummy_tracks: List[TrackedVehicle],
    dummy_cipv_state: VehicleSpatialState,
    dummy_cipv_kinematics: KinematicsData,
    dummy_warning_event: WarningEvent,
) -> None:
    """UT-DSP-07: Verifies stereo horizontal concatenation and vertical dashboard stacking invariants."""
    left, right = dummy_stereo_frames
    h_native, w_native = left.shape[:2]

    display_output = render_stereo_display(
        left_img=left,
        right_img=right,
        frame_id=42,
        timestamp=1317058164.5,
        show_epipolar=True,
        tracks=dummy_tracks,
        track_depths={1: 24.5, 2: 45.0, 3: 60.0},
        in_path_track_ids={1},
        cipv=dummy_cipv_state,
        cipv_kinematics=dummy_cipv_kinematics,
        warning_event=dummy_warning_event,
    )

    expected_height = h_native + 126
    expected_width = w_native * 2
    assert display_output.shape == (expected_height, expected_width, 3)
    assert display_output.dtype == np.uint8


def test_UT_DSP_08_stereo_display_class_state_toggles(monkeypatch: pytest.MonkeyPatch) -> None:
    """UT-DSP-08: Verifies StereoDisplay key-handling state transitions"""
    monkeypatch.setattr("cv2.namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.imshow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.destroyAllWindows", lambda *args, **kwargs: None)

    display = StereoDisplay("Headless Verification Window")
    assert not display.show_epipolar
    assert not display.paused

    dummy_view = np.zeros((501, 2484, 3), dtype=np.uint8)

    # 1. Simulate Spacebar (pause toggle)
    monkeypatch.setattr("cv2.waitKey", lambda delay: ord(" "))
    cont = display.show(dummy_view)
    assert cont is True
    assert display.paused is True

    # 2. Simulate 'E' key (epipolar scanline toggle)
    monkeypatch.setattr("cv2.waitKey", lambda delay: ord("e"))
    cont = display.show(dummy_view)
    assert cont is True
    assert display.show_epipolar is True

    # 3. Simulate 'Q' key (stream termination)
    monkeypatch.setattr("cv2.waitKey", lambda delay: ord("q"))
    cont = display.show(dummy_view)
    assert cont is False

    display.close()
