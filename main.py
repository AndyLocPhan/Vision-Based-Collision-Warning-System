import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set
import cv2
import numpy as np

from src.core.dto import TrackedVehicle
from src.kinematics.depth import StereoDepthEstimator
from src.kinematics.filter import InLaneRelevanceFilter
from src.perception.detector import YOLOVehicleDetector
from src.perception.tracker import ByteVehicleTracker
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor


CLASS_COLORS = {
    "Car": (0, 255, 0),       # Green
    "Van": (255, 191, 0),     # Amber
    "Truck": (0, 140, 255),   # Deep Orange
    "Default": (0, 255, 255),  # Yellow
}


def draw_epipolar_lines(
    image: np.ndarray, line_interval: int = 24, color: tuple = (0, 255, 0)
) -> np.ndarray:
    """Draws horizontal scanlines across an image."""
    annotated = image.copy()
    h, w = annotated.shape[:2]
    for y in range(0, h, line_interval):
        cv2.line(annotated, (0, y), (w, y), color, 1)
    return annotated


def draw_tracked_vehicles(
    image: np.ndarray,
    tracks: List[TrackedVehicle],
    in_path_track_ids: Optional[Set[int]] = None,
) -> np.ndarray:
    """
    Renders clean 2D bounding boxes and compact track IDs only[cite: 3].
    Renders an additional outer bounding box around in-path vehicles.
    Omits class names, confidence scores, and distance tags to prevent clutter[cite: 3].
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]

    for trk in tracks:
        x1, y1, x2, y2 = trk.box
        color = CLASS_COLORS.get(trk.class_name, CLASS_COLORS["Default"])

        # Minimalist 2D bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Compact ID badge in top-left corner
        label = f"ID:{trk.track_id}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
        )
        badge_y1 = max(0, y1 - text_h - baseline - 4)
        badge_y2 = y1

        cv2.rectangle(
            annotated,
            (x1, badge_y1),
            (x1 + text_w + 4, badge_y2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, badge_y2 - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Additional bounding box around in-path vehicle
        if in_path_track_ids and trk.track_id in in_path_track_ids:
            pad = 3
            box_x1 = max(0, x1 - pad)
            box_y1 = max(0, y1 - pad)
            box_x2 = min(w - 1, x2 + pad)
            box_y2 = min(h - 1, y2 + pad)
            cv2.rectangle(
                annotated,
                (box_x1, box_y1),
                (box_x2, box_y2),
                (0, 0, 255),
                2,
            )

    return annotated


def render_telemetry_panel(
    panel_width: int,
    tracks: List[TrackedVehicle],
    track_depths: Dict[int, float],
    panel_height: int = 80,
) -> np.ndarray:
    """
    Constructs a dark dashboard panel below the stereo feed[cite: 3].
    Renders active vehicles as telemetry cards sorted ascending by vehicle track_id[cite: 3].
    """
    panel = np.full((panel_height, panel_width, 3), 24, dtype=np.uint8)

    # Top boundary line
    cv2.line(panel, (0, 0), (panel_width, 0), (60, 60, 60), 2)

    if not tracks:
        cv2.putText(
            panel,
            "NO ACTIVE TARGETS IN SCENE",
            (20, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        return panel

    # Sort tracks strictly by persistent track_id for visual stability across frames
    sorted_tracks = sorted(tracks, key=lambda t: t.track_id)

    card_width = 175
    card_margin = 12
    card_y1 = 10
    card_y2 = panel_height - 10
    max_visible_cards = (panel_width - 20) // (card_width + card_margin)

    for i, trk in enumerate(sorted_tracks[:max_visible_cards]):
        x1 = 16 + i * (card_width + card_margin)
        x2 = x1 + card_width

        color = CLASS_COLORS.get(trk.class_name, CLASS_COLORS["Default"])
        depth_val = track_depths.get(trk.track_id)
        depth_str = f"{depth_val:.1f} m" if depth_val is not None else "--- m"

        # Telemetry Card Container
        cv2.rectangle(panel, (x1, card_y1), (x2, card_y2), (38, 38, 38), -1)
        cv2.rectangle(panel, (x1, card_y1), (x2, card_y2), (70, 70, 70), 1)

        # Left Accent Stripe (Class-coded)
        cv2.rectangle(panel, (x1, card_y1), (x1 + 5, card_y2), color, -1)

        # Line 1: Track ID & Class
        header_text = f"ID: {trk.track_id} | {trk.class_name}"
        cv2.putText(
            panel,
            header_text,
            (x1 + 12, card_y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

        # Line 2: Distance Z
        cv2.putText(
            panel,
            f"Z: {depth_str}",
            (x1 + 12, card_y1 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )

    # Overflow indicator if targets exceed horizontal room
    remaining = len(sorted_tracks) - max_visible_cards
    if remaining > 0:
        cv2.putText(
            panel,
            f"+{remaining} more",
            (panel_width - 90, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )

    return panel


def render_stereo_display(
    left_img: np.ndarray,
    right_img: np.ndarray,
    frame_id: int,
    timestamp: float,
    show_epipolar: bool,
    tracks: Optional[List[TrackedVehicle]] = None,
    track_depths: Optional[Dict[int, float]] = None,
    in_path_track_ids: Optional[Set[int]] = None,
) -> np.ndarray:
    """
    Stacks stereo feeds horizontally and attaches the telemetry panel at the bottom[cite: 3].
    """
    display_left = left_img.copy()
    display_right = right_img.copy()

    # Draw minimal bounding boxes and IDs on the primary left camera feed
    if tracks:
        display_left = draw_tracked_vehicles(
            display_left, tracks, in_path_track_ids=in_path_track_ids
        )

    if show_epipolar:
        display_left = draw_epipolar_lines(display_left, line_interval=24)
        display_right = draw_epipolar_lines(display_right, line_interval=24)

    # 1. Horizontal camera frame concatenation
    combined_views = np.hstack((display_left, display_right))
    combined_h, combined_w = combined_views.shape[:2]
    half_w = combined_w // 2

    cv2.line(combined_views, (half_w, 0),
             (half_w, combined_h), (50, 50, 50), 2)

    # 2. Top Header HUD Bar
    dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    time_str = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    status_color = (0, 255, 0) if show_epipolar else (200, 200, 200)
    lines_status = "ON [yL == yR]" if show_epipolar else "OFF"
    num_tracked = len(tracks) if tracks is not None else 0

    hud_text = (
        f"Frame: {frame_id:04d} | Time: {time_str} | "
        f"Resolution: {left_img.shape[1]}x{left_img.shape[0]} | "
        f"Active Tracks: {num_tracked} | Epipolar Grid (E): {lines_status}"
    )

    cv2.rectangle(combined_views, (0, 0), (combined_w, 28), (20, 20, 20), -1)
    cv2.putText(
        combined_views,
        hud_text,
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        status_color,
        1,
        cv2.LINE_AA,
    )

    # 3. Bottom Telemetry Panel (Sorted by vehicle ID)
    telemetry_panel = render_telemetry_panel(
        panel_width=combined_w,
        tracks=tracks or [],
        track_depths=track_depths or {},
        panel_height=80,
    )

    # 4. Vertical stack: Combined Video Feeds + Bottom Telemetry Panel
    return np.vstack((combined_views, telemetry_panel))


def main():
    parser = argparse.ArgumentParser(
        description="VFCWS Detection, Tracking & Stereo Depth Estimation Visualizer"
    )
    parser.add_argument("--left", type=str, required=True,
                        help="Path to left camera directory")
    parser.add_argument("--right", type=str, required=True,
                        help="Path to right camera directory")
    parser.add_argument("--calib", type=str, default=None,
                        help="Path to calib_cam_to_cam.txt")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to fine-tuned YOLO weights (e.g. models/best.pt)")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Confidence threshold for vehicle detection (0.10 for ByteTrack)")
    parser.add_argument("--fps", type=float, default=10.0,
                        help="Camera nominal playback FPS")
    args = parser.parse_args()

    left_path = Path(args.left)
    right_path = Path(args.right)

    if not left_path.exists() or not right_path.exists():
        print(
            f"[ERROR] Directory not found.\n"
            f"  Left: {left_path.resolve()}\n"
            f"  Right: {right_path.resolve()}"
        )
        return

    loader = StereoFrameLoader(str(left_path), str(right_path), fps=args.fps)
    preprocessor = StereoFramePreprocessor(calib_file_path=args.calib)

    # Read base calibration parameters
    fx_native = getattr(preprocessor, "fx", None)
    baseline = getattr(preprocessor, "baseline", None)
    if hasattr(preprocessor, "calib_data") and isinstance(preprocessor.calib_data, dict):
        fx_native = fx_native or preprocessor.calib_data.get("fx")
        baseline = baseline or preprocessor.calib_data.get("baseline")

    # Native KITTI defaults
    fx_native = float(
        fx_native) if fx_native is not None and fx_native > 0 else 718.856
    baseline = float(
        baseline) if baseline is not None and baseline > 0 else 0.54

    # StereoDepthEstimator and InLaneRelevanceFilter initialized lazily
    depth_estimator: Optional[StereoDepthEstimator] = None
    relevance_filter: Optional[InLaneRelevanceFilter] = None

    # Initialize vehicle detector if model weights are provided
    detector = None
    tracker = None
    if args.weights:
        detector = YOLOVehicleDetector(
            weights_path=args.weights,
            conf_threshold=args.conf,
        )
        tracker = ByteVehicleTracker(
            high_thresh=0.45,
            low_thresh=0.10,
            match_thresh=0.70,
            max_lost_frames=15,
        )
        print(
            f"[INFO] YOLO Vehicle Detector loaded onto device: {detector.device}")
        print("[INFO] ByteTrack Vehicle Tracker initialized.")

    show_epipolar = True
    delay_ms = int(1000.0 / args.fps)

    print("\n--- Playback Controls ---")
    print("  [Space] : Pause / Resume")
    print("  [E]     : Toggle horizontal epipolar alignment lines")
    print("  [ESC]   : Exit")
    print("-------------------------\n")

    paused = False
    current_processed = None
    current_tracks: List[TrackedVehicle] = []
    current_depths: Dict[int, float] = {}
    current_in_path_ids: Set[int] = set()

    while True:
        if not paused:
            raw_pair = loader.get_next_frame()
            if raw_pair is None:
                print("[INFO] Stream exhausted.")
                break
            current_processed = preprocessor.process_pair(raw_pair)

            if current_processed.is_valid:
                # Dynamic scaling matching processed frame resolution
                if depth_estimator is None:
                    current_w = float(current_processed.left_frame.shape[1])
                    native_w = 1242.0  # Standard KITTI rectified reference width
                    scale_x = current_w / native_w
                    fx_scaled = fx_native * scale_x

                    depth_estimator = StereoDepthEstimator(
                        fx=fx_scaled,
                        baseline=baseline,
                        contact_patch_ratio=0.30,
                        min_depth=1.5,
                        max_depth=80.0,
                    )
                    print(
                        f"[INFO] StereoDepthEstimator initialized: "
                        f"fx={fx_scaled:.2f} px (scaled from {fx_native:.2f} "
                        f"by {scale_x:.4f} for {int(current_w)}w), "
                        f"baseline={baseline:.3f} m"
                    )

                    cx_native = 607.1928
                    if hasattr(preprocessor, "calib_data") and isinstance(
                        preprocessor.calib_data, dict
                    ):
                        p2 = preprocessor.calib_data.get("P2")
                        if p2 is not None and hasattr(p2, "shape") and p2.shape == (3, 4):
                            cx_native = float(p2[0, 2])
                        elif "cx" in preprocessor.calib_data:
                            cx_native = float(preprocessor.calib_data["cx"])
                    elif hasattr(preprocessor, "cx"):
                        cx_native = float(preprocessor.cx)

                    cx_scaled = cx_native * scale_x
                    relevance_filter = InLaneRelevanceFilter(
                        fx=fx_scaled,
                        cx=cx_scaled,
                        lane_width=3.60,
                        lateral_offset=0.0,
                        min_depth=1.5,
                        max_depth=80.0,
                    )
                    print(
                        f"[INFO] InLaneRelevanceFilter initialized: "
                        f"cx={cx_scaled:.2f} px, lane_width=3.60 m"
                    )

                # Perception Pipeline: Detection -> Tracking -> Depth -> In-Path Filter
                if detector and tracker:
                    detections = detector.detect(current_processed.left_frame)
                    current_tracks = tracker.update(detections)

                    if current_tracks and depth_estimator:
                        current_depths, _ = depth_estimator.process_frame(
                            tracks=current_tracks,
                            frame_left=current_processed.left_frame,
                            frame_right=current_processed.right_frame,
                        )
                        if relevance_filter:
                            spatial_states, cipv = relevance_filter.filter_vehicles(
                                tracks=current_tracks,
                                track_depths=current_depths,
                            )
                            current_in_path_ids = {
                                cipv.track_id} if cipv is not None else set()
                        else:
                            current_in_path_ids = set()
                    else:
                        current_depths = {}
                        current_in_path_ids = set()
                else:
                    current_tracks = []
                    current_depths = {}
                    current_in_path_ids = set()

        if current_processed is not None:
            view = render_stereo_display(
                current_processed.left_frame,
                current_processed.right_frame,
                current_processed.frame_id,
                current_processed.timestamp,
                show_epipolar=show_epipolar,
                tracks=current_tracks,
                track_depths=current_depths,
                in_path_track_ids=current_in_path_ids,
            )
            cv2.imshow("VFCWS - Stereo Depth Estimation & Tracking", view)

        key = cv2.waitKey(delay_ms if not paused else 30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("e"), ord("E")):
            show_epipolar = not show_epipolar

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
