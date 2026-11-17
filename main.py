"""
VFCWS - Forward Collision Warning System Main Pipeline Controller.

Coordinates:
  - Command-line interface parsing and Configuration Manager initialization.
  - Ingestion (StereoFrameLoader, StereoFramePreprocessor).
  - Perception (YOLO Detector, ByteTrack Vehicle Tracker).
  - Kinematics (Stereo Depth, In-Lane Relevance Filter, KinematicsCalculator).
  - Safety & Policy (TtcDistanceWarningPolicy, RuleBaseWarningEngine).
  - Warning Event Logging (WarningEventLogger).
  - Visual Presentation (StereoDisplay).
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.config.config_manager import ConfigManager
from src.core.dto import (
    CollisionRiskState,
    KinematicsData,
    TrackedVehicle,
    VehicleSpatialState,
    WarningEvent,
)
from src.display.display import StereoDisplay
from src.display.logger import WarningEventLogger
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor
from src.kinematics.depth import StereoDepthEstimator
from src.kinematics.filter import InLaneRelevanceFilter
from src.kinematics.kinematicsCalculator import KinematicsCalculator
from src.perception.detector import YOLOVehicleDetector
from src.perception.tracker import ByteVehicleTracker
from src.warning.engine import RuleBaseWarningEngine
from src.warning.ttc_policy import TtcDistanceWarningPolicy

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent / "src" /
    "config" / "parameters_config.yaml"
)


def get_required_param(section: Dict[str, Any], section_name: str, key: str) -> Any:
    """Retrieves a required parameter from a loaded configuration section."""
    if key not in section:
        raise KeyError(
            f"Missing required parameter '{section_name}.{key}' in configuration file."
        )
    return section[key]


def parse_arguments() -> argparse.Namespace:
    """Parses command-line input paths for the VFCWS application."""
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
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML/JSON config file (default: src/config/parameters_config.yaml)",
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

    if args.calib is not None:
        calib_path = Path(args.calib)
        if not calib_path.exists() or not calib_path.is_file():
            print(
                f"[ERROR] Calibration file not found.\n"
                f"  Calib: {calib_path.resolve()}"
            )
            return

    # 1. Initialize Configuration Manager from YAML/JSON config file
    config_mgr = ConfigManager(config_path=args.config)

    camera_cfg = config_mgr.camera
    detector_cfg = config_mgr.detector
    tracker_cfg = config_mgr.tracker
    depth_cfg = config_mgr.depth
    lane_cfg = config_mgr.lane_filter
    kinematics_cfg = config_mgr.kinematics
    display_cfg = config_mgr.display

    fps = float(get_required_param(camera_cfg, "camera", "fps"))
    weights_path = get_required_param(detector_cfg, "detector", "weights_path")
    conf_thresh = float(get_required_param(
        detector_cfg, "detector", "conf_threshold"))

    # 2. Ingestion Subsystem
    loader = StereoFrameLoader(str(left_path), str(right_path), fps=fps)
    preprocessor = StereoFramePreprocessor(calib_file_path=args.calib)

    # Resolve optical calibration parameters (calib file overrides config values)
    fx_native = getattr(preprocessor, "fx", None)
    baseline = getattr(preprocessor, "baseline", None)
    if hasattr(preprocessor, "calib_data") and isinstance(preprocessor.calib_data, dict):
        fx_native = fx_native or preprocessor.calib_data.get("fx")
        baseline = baseline or preprocessor.calib_data.get("baseline")

    fx_native = (
        float(fx_native)
        if fx_native and fx_native > 0
        else float(get_required_param(camera_cfg, "camera", "fx_native"))
    )
    baseline = (
        float(baseline)
        if baseline and baseline > 0
        else float(get_required_param(camera_cfg, "camera", "baseline_m"))
    )

    # 3. Perception Subsystem (Detector & Tracker)
    detector: Optional[YOLOVehicleDetector] = None
    tracker: Optional[ByteVehicleTracker] = None

    if weights_path:
        detector = YOLOVehicleDetector(
            weights_path=str(weights_path),
            conf_threshold=conf_thresh,
        )
        tracker = ByteVehicleTracker(
            high_thresh=float(get_required_param(
                tracker_cfg, "tracker", "high_thresh")),
            low_thresh=float(get_required_param(
                tracker_cfg, "tracker", "low_thresh")),
            match_thresh=float(get_required_param(
                tracker_cfg, "tracker", "match_thresh")),
            max_lost_frames=int(
                get_required_param(tracker_cfg, "tracker", "max_lost_frames")
            ),
        )
        print(
            f"[INFO] YOLO Vehicle Detector loaded onto device: {detector.device}")
        print("[INFO] ByteTrack Vehicle Tracker initialized.")

    # Spatial geometry modules (initialized on first valid frame resolution)
    depth_estimator: Optional[StereoDepthEstimator] = None
    relevance_filter: Optional[InLaneRelevanceFilter] = None

    # 4. Motion Estimation, Risk Policy, and Warning Engine
    kinematics_calc = KinematicsCalculator(
        window_size=int(get_required_param(
            kinematics_cfg, "kinematics", "window_size")),
        min_samples=int(get_required_param(
            kinematics_cfg, "kinematics", "min_samples")),
        max_ttc=float(get_required_param(
            kinematics_cfg, "kinematics", "max_ttc")),
        max_jump_m=float(get_required_param(
            kinematics_cfg, "kinematics", "max_jump_m")),
        closing_thresh_mps=float(
            get_required_param(kinematics_cfg, "kinematics",
                               "closing_thresh_mps")
        ),
    )
    warning_policy = TtcDistanceWarningPolicy(config_mgr.get_policy_config())
    warning_engine = RuleBaseWarningEngine(
        config_mgr.get_warning_engine_config())

    # 5. Warning Event Logger
    warning_logger = WarningEventLogger(
        left_path=left_path,
        transitions_only=True,
    )

    # 6. Visual Display Manager
    window_name = str(get_required_param(
        display_cfg, "display", "window_name"))
    display = StereoDisplay(window_name=window_name)
    display.show_epipolar = bool(
        get_required_param(display_cfg, "display", "show_epipolar")
    )
    delay_ms = int(1000.0 / fps)

    print("\n--- VFCWS Playback Controls ---")
    print("  [Space] : Pause / Resume")
    print("  [E]     : Toggle horizontal epipolar scanlines")
    print("  [Q/ESC] : Exit system")
    print("--------------------------------\n")

    current_processed = None
    current_tracks: List[TrackedVehicle] = []
    current_depths: Dict[int, float] = {}
    current_in_path_ids: Set[int] = set()
    current_cipv: Optional[VehicleSpatialState] = None
    current_kinematics: Optional[KinematicsData] = None
    current_warning: Optional[WarningEvent] = None

    try:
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
                        current_w = float(
                            current_processed.left_frame.shape[1])
                        ref_w = float(
                            get_required_param(
                                camera_cfg, "camera", "reference_width")
                        )
                        scale_x = current_w / ref_w
                        fx_scaled = fx_native * scale_x

                        min_depth_m = float(
                            get_required_param(
                                depth_cfg, "depth", "min_depth_m")
                        )
                        max_depth_m = float(
                            get_required_param(
                                depth_cfg, "depth", "max_depth_m")
                        )

                        depth_estimator = StereoDepthEstimator(
                            fx=fx_scaled,
                            baseline=baseline,
                            contact_patch_ratio=float(
                                get_required_param(
                                    depth_cfg, "depth", "contact_patch_ratio"
                                )
                            ),
                            min_depth=min_depth_m,
                            max_depth=max_depth_m,
                        )

                        cx_native = None
                        if hasattr(preprocessor, "calib_data") and isinstance(
                            preprocessor.calib_data, dict
                        ):
                            p2 = preprocessor.calib_data.get("P2")
                            if (
                                p2 is not None
                                and hasattr(p2, "shape")
                                and p2.shape == (3, 4)
                            ):
                                cx_native = float(p2[0, 2])
                            elif "cx" in preprocessor.calib_data:
                                cx_native = float(
                                    preprocessor.calib_data["cx"])
                        elif hasattr(preprocessor, "cx"):
                            cx_native = float(preprocessor.cx)

                        if cx_native is None or cx_native <= 0:
                            cx_native = float(
                                get_required_param(
                                    camera_cfg, "camera", "cx_native")
                            )

                        cx_scaled = cx_native * scale_x
                        relevance_filter = InLaneRelevanceFilter(
                            fx=fx_scaled,
                            cx=cx_scaled,
                            lane_width=float(
                                get_required_param(
                                    lane_cfg, "lane_filter", "lane_width_m"
                                )
                            ),
                            lateral_offset=float(
                                get_required_param(
                                    lane_cfg, "lane_filter", "lateral_offset_m"
                                )
                            ),
                            min_depth=min_depth_m,
                            max_depth=max_depth_m,
                        )
                        print(
                            f"[INFO] Pipeline geometry configured: fx={fx_scaled:.1f}px, "
                            f"cx={cx_scaled:.1f}px, baseline={baseline:.3f}m"
                        )

                    # Perception -> Tracking -> Depth -> In-Path Filtering -> Kinematics -> Risk -> Warning
                    if detector and tracker and depth_estimator and relevance_filter:
                        detections = detector.detect(
                            current_processed.left_frame)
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

                    # Log Warning Event transitions to CSV
                    if current_warning is not None:
                        warning_logger.log_event(
                            event=current_warning,
                            frame_id=current_processed.frame_id,
                        )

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

    finally:
        # Guarantee flushing and clean closure of event logs and OpenCV windows
        warning_logger.close()
        display.close()


if __name__ == "__main__":
    main()
