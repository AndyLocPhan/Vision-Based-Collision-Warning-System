"""
Standalone End-to-End Pipeline Latency Benchmark for VFCWS.

Measures per-frame and per-stage latency from the moment a stereo frame pair
is loaded until the collision warning status is determined, without GUI
rendering overhead or modifying main.py.

Usage:
    python benchmark_latency.py \
        --left data/sample_03/image_02/data \
        --right data/sample_03/image_03/data \
        --calib data/sample_03/calib_cam_to_cam.txt \
        --warmup 2 \
        --csv latency_report.csv
"""

import argparse
import csv
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from src.config.config_manager import ConfigManager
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
    Path(__file__).resolve().parent / "src"
    / "config" / "parameters_config.yaml"
)

STAGE_KEYS = (
    "load_ms",
    "preprocess_ms",
    "detect_ms",
    "track_ms",
    "depth_ms",
    "filter_ms",
    "kinematics_ms",
    "warning_ms",
    "total_pipeline_ms",
)


def get_required_param(
    section: Dict[str, Any], section_name: str, key: str
) -> Any:
    """Retrieves a required parameter from a loaded configuration section."""
    if key not in section:
        raise KeyError(
            f"Missing required parameter '{section_name}.{key}' "
            f"in configuration file."
        )
    return section[key]


def parse_arguments() -> argparse.Namespace:
    """Parses CLI arguments for the standalone latency benchmark."""
    parser = argparse.ArgumentParser(
        description="VFCWS Standalone Pipeline Latency Benchmark"
    )
    parser.add_argument(
        "--left", type=str, required=True, help="Path to left camera directory"
    )
    parser.add_argument(
        "--right",
        type=str,
        required=True,
        help="Path to right camera directory",
    )
    parser.add_argument(
        "--calib",
        type=str,
        required=True,
        help="Path to calib_cam_to_cam.txt",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help=(
            "Path to YAML/JSON config file "
            "(default: src/config/parameters_config.yaml)"
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of initial warmup frames excluded from summary stats",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on total frames to benchmark",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to export per-frame latency metrics as CSV",
    )
    return parser.parse_args()


def compute_stats(values: List[float]) -> Dict[str, float]:
    """Computes mean, min, P50, P95, and max for a list of timings (ms)."""
    ordered = sorted(values)
    count = len(ordered)
    p50_idx = min(count - 1, max(0, math.ceil(0.50 * count) - 1))
    p95_idx = min(count - 1, max(0, math.ceil(0.95 * count) - 1))
    return {
        "mean": sum(ordered) / count,
        "min": ordered[0],
        "p50": ordered[p50_idx],
        "p95": ordered[p95_idx],
        "max": ordered[-1],
    }


def print_benchmark_report(
    records: List[Dict[str, Any]],
    fps: float,
    warmup: int,
) -> None:
    """Prints end-to-end and per-stage latency statistics to stdout."""
    evaluated = records[warmup:] if len(records) > warmup else records
    if not evaluated:
        print("[WARN] No valid frames evaluated.")
        return

    budget_ms = 1000.0 / fps if fps > 0 else 0.0
    totals = [r["total_pipeline_ms"] for r in evaluated]
    total_stats = compute_stats(totals)
    eff_fps = 1000.0 / total_stats["mean"] if total_stats["mean"] > 0 else 0.0
    over_budget = (
        sum(1 for val in totals if val > budget_ms) if budget_ms > 0 else 0
    )

    print("\n================ VFCWS Latency Benchmark Report ================")
    print(
        f"  Frames Measured  : {len(evaluated)} "
        f"(excluded {min(warmup, len(records))} warmup)"
    )
    print(
        f"  Target Budget    : {budget_ms:.2f} ms/frame ({fps:.1f} FPS)"
    )
    print(
        f"  End-to-End Mean  : {total_stats['mean']:.2f} ms "
        f"({eff_fps:.1f} FPS)"
    )
    print(
        f"  Min / P50 / P95  : {total_stats['min']:.2f} / "
        f"{total_stats['p50']:.2f} / {total_stats['p95']:.2f} ms"
    )
    print(f"  Max Latency      : {total_stats['max']:.2f} ms")
    print(
        f"  Over Budget      : {over_budget}/{len(evaluated)} frames "
        f"({(100.0 * over_budget / len(evaluated)):.1f}%)"
    )
    print("----------------------------------------------------------------")
    print(
        f"  {'Stage':<20} {'Mean (ms)':>10} "
        f"{'P95 (ms)':>10} {'Max (ms)':>10}"
    )
    print("----------------------------------------------------------------")

    for key in STAGE_KEYS:
        stats = compute_stats([r[key] for r in evaluated])
        print(
            f"  {key:<20} {stats['mean']:>10.2f} "
            f"{stats['p95']:>10.2f} {stats['max']:>10.2f}"
        )
    print("================================================================\n")


def export_csv(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports per-frame latency breakdown to a CSV file."""
    if not records:
        return

    fieldnames = [
        "frame_id",
        "num_tracks",
        "warning_level",
        *STAGE_KEYS,
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            formatted = {
                "frame_id": row["frame_id"],
                "num_tracks": row["num_tracks"],
                "warning_level": row["warning_level"],
            }
            for key in STAGE_KEYS:
                formatted[key] = f"{row[key]:.3f}"
            writer.writerow(formatted)
    print(f"[INFO] Latency CSV exported to: {output_path.resolve()}")


def run_benchmark(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Initializes the headless VFCWS pipeline and benchmarks each frame."""
    left_path = Path(args.left)
    right_path = Path(args.right)
    calib_path = Path(args.calib)

    if not left_path.exists() or not right_path.exists():
        raise FileNotFoundError(
            f"Stereo directory not found: {left_path} | {right_path}"
        )
    if not calib_path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {calib_path}")

    config_mgr = ConfigManager(config_path=args.config)
    camera_cfg = config_mgr.camera
    detector_cfg = config_mgr.detector
    tracker_cfg = config_mgr.tracker
    depth_cfg = config_mgr.depth
    lane_cfg = config_mgr.lane_filter
    kinematics_cfg = config_mgr.kinematics

    fps = float(get_required_param(camera_cfg, "camera", "fps"))
    weights_path = get_required_param(detector_cfg, "detector", "weights_path")
    conf_thresh = float(
        get_required_param(detector_cfg, "detector", "conf_threshold")
    )
    if not weights_path or not str(weights_path).strip():
        raise ValueError(
            "Missing required 'detector.weights_path' in configuration file."
        )

    loader = StereoFrameLoader(str(left_path), str(right_path), fps=fps)
    preprocessor = StereoFramePreprocessor(calib_file_path=str(calib_path))

    # Resolve optical calibration parameters (calib overrides config)
    fx_native = getattr(preprocessor, "fx", None)
    baseline = getattr(preprocessor, "baseline", None)
    cx_native: Optional[float] = getattr(preprocessor, "cx", None)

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
    if cx_native is None or cx_native <= 0:
        cx_native = float(
            get_required_param(camera_cfg, "camera", "cx_native")
        )

    detector = YOLOVehicleDetector(
        weights_path=str(weights_path),
        conf_threshold=conf_thresh,
    )
    tracker = ByteVehicleTracker(
        high_thresh=float(
            get_required_param(tracker_cfg, "tracker", "high_thresh")
        ),
        low_thresh=float(
            get_required_param(tracker_cfg, "tracker", "low_thresh")
        ),
        match_thresh=float(
            get_required_param(tracker_cfg, "tracker", "match_thresh")
        ),
        max_lost_frames=int(
            get_required_param(tracker_cfg, "tracker", "max_lost_frames")
        ),
    )

    target_w = float(StereoFramePreprocessor.TARGET_SIZE[0])
    ref_w = float(get_required_param(camera_cfg, "camera", "reference_width"))
    scale_x = target_w / ref_w
    fx_scaled = fx_native * scale_x
    cx_scaled = cx_native * scale_x

    min_depth_m = float(get_required_param(depth_cfg, "depth", "min_depth_m"))
    max_depth_m = float(get_required_param(depth_cfg, "depth", "max_depth_m"))

    depth_estimator = StereoDepthEstimator(
        fx=fx_scaled,
        baseline=baseline,
        contact_patch_ratio=float(
            get_required_param(depth_cfg, "depth", "contact_patch_ratio")
        ),
        min_depth=min_depth_m,
        max_depth=max_depth_m,
    )
    relevance_filter = InLaneRelevanceFilter(
        fx=fx_scaled,
        cx=cx_scaled,
        lane_width=float(
            get_required_param(lane_cfg, "lane_filter", "lane_width_m")
        ),
        lateral_offset=float(
            get_required_param(lane_cfg, "lane_filter", "lateral_offset_m")
        ),
        min_depth=min_depth_m,
        max_depth=max_depth_m,
    )
    kinematics_calc = KinematicsCalculator(
        window_size=int(
            get_required_param(kinematics_cfg, "kinematics", "window_size")
        ),
        min_samples=int(
            get_required_param(kinematics_cfg, "kinematics", "min_samples")
        ),
        max_ttc=float(
            get_required_param(kinematics_cfg, "kinematics", "max_ttc")
        ),
        max_jump_m=float(
            get_required_param(kinematics_cfg, "kinematics", "max_jump_m")
        ),
        closing_thresh_mps=float(
            get_required_param(
                kinematics_cfg, "kinematics", "closing_thresh_mps"
            )
        ),
    )
    warning_policy = TtcDistanceWarningPolicy(config_mgr.get_policy_config())
    warning_engine = RuleBaseWarningEngine(
        config_mgr.get_warning_engine_config()
    )

    records: List[Dict[str, Any]] = []
    frame_count = 0

    while True:
        if args.max_frames is not None and frame_count >= args.max_frames:
            break

        t_load_start = time.perf_counter()
        raw_pair = loader.get_next_frame()
        t_loaded = time.perf_counter()

        if raw_pair is None:
            break

        processed = preprocessor.process_pair(raw_pair)
        t_preproc = time.perf_counter()

        if not processed.is_valid:
            continue

        detections = detector.detect(processed.left_frame)
        t_detect = time.perf_counter()

        tracks = tracker.update(detections)
        t_track = time.perf_counter()

        track_depths, _ = depth_estimator.process_frame(
            tracks=tracks,
            frame_left=processed.left_frame,
            frame_right=processed.right_frame,
        )
        t_depth = time.perf_counter()

        spatial_states, cipv = relevance_filter.filter_vehicles(
            tracks=tracks,
            track_depths=track_depths,
        )
        t_filter = time.perf_counter()

        kinematics_calc.update_trajectories(
            spatial_states=spatial_states,
            timestamp=processed.timestamp,
        )
        kinematics = kinematics_calc.compute_kinematics(
            cipv=cipv,
            timestamp=processed.timestamp,
        )
        t_kin = time.perf_counter()

        risk_state = warning_policy.evaluate_risk(
            kinematics=kinematics,
            timestamp=processed.timestamp,
        )
        warning_event = warning_engine.process_risk_state(
            risk_state=risk_state,
            timestamp=processed.timestamp,
        )
        t_warn = time.perf_counter()

        records.append(
            {
                "frame_id": processed.frame_id,
                "num_tracks": len(tracks),
                "warning_level": warning_event.warning_level.name,
                "load_ms": (t_loaded - t_load_start) * 1000.0,
                "preprocess_ms": (t_preproc - t_loaded) * 1000.0,
                "detect_ms": (t_detect - t_preproc) * 1000.0,
                "track_ms": (t_track - t_detect) * 1000.0,
                "depth_ms": (t_depth - t_track) * 1000.0,
                "filter_ms": (t_filter - t_depth) * 1000.0,
                "kinematics_ms": (t_kin - t_filter) * 1000.0,
                "warning_ms": (t_warn - t_kin) * 1000.0,
                "total_pipeline_ms": (t_warn - t_load_start) * 1000.0,
            }
        )
        frame_count += 1

    print_benchmark_report(records, fps=fps, warmup=max(0, args.warmup))
    if args.csv:
        export_csv(records, Path(args.csv))

    return records


if __name__ == "__main__":
    run_benchmark(parse_arguments())
