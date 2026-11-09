"""
VFCWS - Forward Collision Warning System Main Pipeline Controller.

Coordinates:
  - Command-line parsing.
  - Ingestion (StereoFrameLoader, Preprocessor).
  - Perception (YOLO Detector, ByteTrack Vehicle Tracker).
  - Geometry & Motion (Stereo Depth, In-Lane Relevance Filter, KinematicsCalculator).
  - Safety & Policy (TtcDistanceWarningPolicy, RuleBaseWarningEngine).
  - Visual Presentation (StereoDisplay).
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set

from src.core.dto import (
    CollisionRiskState,
    KinematicsData,
    TrackedVehicle,
    VehicleSpatialState,
    WarningEvent,
)
from src.display.display import StereoDisplay
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor
from src.kinematics.depth import StereoDepthEstimator
from src.kinematics.filter import InLaneRelevanceFilter
from src.kinematics.kinematicsCalculator import KinematicsCalculator
from src.perception.detector import YOLOVehicleDetector
from src.perception.tracker import ByteVehicleTracker
from src.warning.engine import RuleBaseWarningEngine
from src.warning.ttc_policy import TtcDistanceWarningPolicy


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for the VFCWS application."""
    parser = argparse.ArgumentParser(
        description="Vision-based Forward Collision Warning System (VFCWS)"
    )
    parser.add_argument(
        "--left", type=str, required=True, help="Path to left camera directory"
    )
    parser.add_argument(
        "--right", type=str, required=True, help="Path to right camera directory"
    )
    parser.add_argument(
        "--calib", type=str, default=None, help="Path to calib_cam_to_cam.txt"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to fine-tuned YOLO weights (e.g., models/best.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.10,
        help="Confidence threshold for vehicle detector (default: 0.10)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Camera nominal playback FPS (default: 10.0)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    left_path = Path(args.left)
    right_path = Path(args.right)

    if not left_path.exists() or not right_path.exists():
        print(
            f"[ERROR] Directory not found.\n"
            f"  Left: {left_path.resolve()}\n"
            f"  Right: {right_path.resolve()}"
        )
        return

    # Ingestion Subsystem
    loader = StereoFrameLoader(str(left_path), str(right_path), fps=args.fps)
    preprocessor = StereoFramePreprocessor(calib_file_path=args.calib)

    # Resolve optical calibration parameters (fallback to standard KITTI defaults)
    fx_native = getattr(preprocessor, "fx", None)
    baseline = getattr(preprocessor, "baseline", None)
    if hasattr(preprocessor, "calib_data") and isinstance(preprocessor.calib_data, dict):
        fx_native = fx_native or preprocessor.calib_data.get("fx")
        baseline = baseline or preprocessor.calib_data.get("baseline")

    fx_native = float(
        fx_native) if fx_native is not None and fx_native > 0 else 718.856
    baseline = float(
        baseline) if baseline is not None and baseline > 0 else 0.54

    # Perception Subsystem (Detector & Tracker)
    detector: Optional[YOLOVehicleDetector] = None
    tracker: Optional[ByteVehicleTracker] = None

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

    # Lazy-initialized spatial geometry modules
    depth_estimator: Optional[StereoDepthEstimator] = None
    relevance_filter: Optional[InLaneRelevanceFilter] = None

    # Motion Estimation, Risk Policy, and Warning Engine with native default parameters
    kinematics_calc = KinematicsCalculator()
    warning_policy = TtcDistanceWarningPolicy()
    warning_engine = RuleBaseWarningEngine()

    # Visual Display Manager
    display = StereoDisplay("VFCWS - Forward Collision Warning System")
    delay_ms = int(1000.0 / args.fps)

    print("\n--- VFCWS Playback Controls ---")
    print("  [Space] : Pause / Resume")
    print("  [E]     : Toggle horizontal epipolar scanline grid")
    print("  [Q/ESC] : Exit system")
    print("--------------------------------\n")

    current_processed = None
    current_tracks: List[TrackedVehicle] = []
    current_depths: Dict[int, float] = {}
    current_in_path_ids: Set[int] = set()
    current_cipv: Optional[VehicleSpatialState] = None
    current_kinematics: Optional[KinematicsData] = None
    current_warning: Optional[WarningEvent] = None

    # Main Pipeline Execution Loop
    while True:
        if not display.paused:
            raw_pair = loader.get_next_frame()
            if raw_pair is None:
                print("[INFO] Stream exhausted.")
                break

            current_processed = preprocessor.process_pair(raw_pair)

            if current_processed.is_valid:
                # Dynamic scaling to match processed frame resolution
                if depth_estimator is None:
                    current_w = float(current_processed.left_frame.shape[1])
                    native_w = 1242.0
                    scale_x = current_w / native_w
                    fx_scaled = fx_native * scale_x

                    depth_estimator = StereoDepthEstimator(
                        fx=fx_scaled,
                        baseline=baseline,
                        contact_patch_ratio=0.30,
                        min_depth=1.5,
                        max_depth=80.0,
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
                        f"[INFO] Pipeline geometry configured: fx={fx_scaled:.1f}px, "
                        f"cx={cx_scaled:.1f}px, baseline={baseline:.3f}m"
                    )

                # Perception -> Tracking -> Depth -> In-Path Filtering -> Kinematics -> Risk -> Warning
                if detector and tracker and depth_estimator and relevance_filter:
                    detections = detector.detect(current_processed.left_frame)
                    current_tracks = tracker.update(detections)

                    current_depths, _ = depth_estimator.process_frame(
                        tracks=current_tracks,
                        frame_left=current_processed.left_frame,
                        frame_right=current_processed.right_frame,
                    )

                    spatial_states, current_cipv = relevance_filter.filter_vehicles(
                        tracks=current_tracks,
                        track_depths=current_depths,
                    )
                    current_in_path_ids = (
                        {current_cipv.track_id} if current_cipv is not None else set()
                    )

                    # Kinematics Motion Estimation & TTC
                    kinematics_calc.update_trajectories(
                        spatial_states=spatial_states,
                        timestamp=current_processed.timestamp,
                    )
                    current_kinematics = kinematics_calc.compute_kinematics(
                        cipv=current_cipv,
                        timestamp=current_processed.timestamp,
                    )

                    # Collision Risk Assessment & Warning Engine FSM
                    risk_state: CollisionRiskState = warning_policy.evaluate_risk(
                        kinematics=current_kinematics,
                        timestamp=current_processed.timestamp,
                    )
                    current_warning = warning_engine.process_risk_state(
                        risk_state=risk_state,
                        timestamp=current_processed.timestamp,
                    )
                else:
                    current_tracks = []
                    current_depths = {}
                    current_in_path_ids = set()
                    current_cipv = None
                    current_kinematics = None
                    current_warning = None

        # Display Rendering Cycle
        if current_processed is not None:
            view = display.render(
                left_img=current_processed.left_frame,
                right_img=current_processed.right_frame,
                frame_id=current_processed.frame_id,
                timestamp=current_processed.timestamp,
                tracks=current_tracks,
                track_depths=current_depths,
                in_path_track_ids=current_in_path_ids,
                cipv=current_cipv,
                cipv_kinematics=current_kinematics,
                warning_event=current_warning,
            )

            should_continue = display.show(view, delay_ms=delay_ms)
            if not should_continue:
                break

    display.close()


if __name__ == "__main__":
    main()
