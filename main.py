import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np

from src.core.dto import BoundingBox2D, TrackedVehicle
from src.perception.detector import YOLOVehicleDetector
from src.perception.tracker import ByteVehicleTracker
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor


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
    image: np.ndarray, tracks: List[TrackedVehicle]
) -> np.ndarray:
    """Renders 2D bounding boxes, persistent Track IDs, class labels, and confidence."""
    annotated = image.copy()
    color_palette = {
        "Car": (0, 255, 0),      # Bright Green
        "Van": (255, 191, 0),    # Amber
        "Truck": (0, 140, 255),  # Deep Orange
    }

    for trk in tracks:
        x1, y1, x2, y2 = trk.box
        color = color_palette.get(trk.class_name, (0, 255, 255))

        # Draw 2D bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Render label with persistent track ID
        label = f"ID:{trk.track_id} {trk.class_name} {trk.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
        )
        label_y1 = max(0, y1 - text_h - baseline - 4)
        label_y2 = y1

        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (x1 + text_w + 4, label_y2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, label_y2 - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return annotated


def render_stereo_display(
    left_img: np.ndarray,
    right_img: np.ndarray,
    frame_id: int,
    timestamp: float,
    show_epipolar: bool,
    tracks: Optional[List[TrackedVehicle]] = None,
) -> np.ndarray:
    """Stacks stereo feeds horizontally with diagnostic HUD, epipolar guides, and tracked vehicles."""
    display_left = left_img.copy()
    display_right = right_img.copy()

    # Draw tracked vehicle bounding boxes and IDs on the primary left camera feed
    if tracks:
        display_left = draw_tracked_vehicles(display_left, tracks)

    if show_epipolar:
        display_left = draw_epipolar_lines(display_left, line_interval=24)
        display_right = draw_epipolar_lines(display_right, line_interval=24)

    combined = np.hstack((display_left, display_right))
    combined_h, combined_w = combined.shape[:2]
    half_w = combined_w // 2

    cv2.line(combined, (half_w, 0), (half_w, combined_h), (50, 50, 50), 2)

    dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    time_str = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    status_color = (0, 255, 0) if show_epipolar else (200, 200, 200)
    lines_status = "ON [yL == yR]" if show_epipolar else "OFF"
    num_tracked = len(tracks) if tracks is not None else 0
    hud_text = (
        f"Frame: {frame_id:04d} | Time: {time_str} | "
        f"Shape: {left_img.shape[1]}x{left_img.shape[0]} | "
        f"Tracks: {num_tracked} | Epipolar Grid (E): {lines_status}"
    )

    cv2.rectangle(combined, (0, 0), (combined_w, 30), (20, 20, 20), -1)
    cv2.putText(
        combined,
        hud_text,
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        status_color,
        1,
        cv2.LINE_AA,
    )
    return combined


def main():
    parser = argparse.ArgumentParser(
        description="VFCWS Ingestion, Preprocessing, Detection & Tracking Visualizer"
    )
    parser.add_argument("--left", type=str, required=True,
                        help="Path to left camera directory")
    parser.add_argument("--right", type=str, required=True,
                        help="Path to right camera directory")
    parser.add_argument("--calib", type=str, default=None,
                        help="Path to calib_cam_to_cam.txt")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to fine-tuned YOLO weights (e.g. models/best.pt)")
    parser.add_argument("--conf", type=float, default=0.10,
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

    # Initialize vehicle detector if model weights are provided
    detector = None
    tracker = None
    if args.weights:
        detector = YOLOVehicleDetector(
            weights_path=args.weights,
            conf_threshold=args.conf,
        )
        # Initialize ByteTrack with aligned primary/secondary thresholds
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

    while True:
        if not paused:
            raw_pair = loader.get_next_frame()
            if raw_pair is None:
                print("[INFO] Stream exhausted.")
                break
            current_processed = preprocessor.process_pair(raw_pair)

            # Detection & Tracking pipeline
            if detector and tracker and current_processed.is_valid:
                detections = detector.detect(current_processed.left_frame)
                current_tracks = tracker.update(detections)
            else:
                current_tracks = []

        if current_processed is not None:
            view = render_stereo_display(
                current_processed.left_frame,
                current_processed.right_frame,
                current_processed.frame_id,
                current_processed.timestamp,
                show_epipolar=show_epipolar,
                tracks=current_tracks,
            )
            cv2.imshow("VFCWS - Stereo Rectification & Vehicle Tracking", view)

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
