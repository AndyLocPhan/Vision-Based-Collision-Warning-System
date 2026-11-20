"""
End-to-End System Integration Test Suite
(tests/integration/test_end_to_end_integration.py).

"""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch
import cv2
import numpy as np
import pytest

import main as app_main
from src.core.dto import BoundingBox2D
import src.display.logger as logger_mod
from src.perception.tracker import SingleTrack


REAL_DEFAULT_CONFIG = app_main.DEFAULT_CONFIG_PATH


# -----------------------------------------------------------------------------
# Synthetic Stereo Dataset & Test Harness Utilities
# -----------------------------------------------------------------------------

def build_kitti_calib_text(width: int = 1242, height: int = 375) -> str:
    """Builds KITTI calib_cam_to_cam.txt content matching (width, height)."""
    size_str = f"{float(width):.6e} {float(height):.6e}"
    return (
        "calib_time: 09-Jan-2012 13:57:47\n"
        "corner_dist: 9.950000e-02\n"
        f"S_02: {size_str}\n"
        "K_02: 7.188560e+02 0.000000e+00 6.071928e+02 "
        "0.000000e+00 7.188560e+02 1.852157e+02 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "D_02: 0.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00\n"
        "R_02: 1.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 1.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "T_02: 0.000000e+00 0.000000e+00 0.000000e+00\n"
        f"S_rect_02: {size_str}\n"
        "R_rect_02: 1.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 1.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "P_rect_02: 7.188560e+02 0.000000e+00 6.071928e+02 0.000000e+00 "
        "0.000000e+00 7.188560e+02 1.852157e+02 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n"
        f"S_03: {size_str}\n"
        "K_03: 7.188560e+02 0.000000e+00 6.071928e+02 "
        "0.000000e+00 7.188560e+02 1.852157e+02 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "D_03: 0.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00\n"
        "R_03: 1.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 1.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "T_03: -5.400000e-01 0.000000e+00 0.000000e+00\n"
        f"S_rect_03: {size_str}\n"
        "R_rect_03: 1.000000e+00 0.000000e+00 0.000000e+00 "
        "0.000000e+00 1.000000e+00 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00\n"
        "P_rect_03: 7.188560e+02 0.000000e+00 6.071928e+02 -3.881822e+02 "
        "0.000000e+00 7.188560e+02 1.852157e+02 0.000000e+00 "
        "0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n"
    )


def render_synthetic_stereo_pair(
    targets_640: List[Tuple[Tuple[int, int, int, int], int]],
    seed: int = 42,
    image_size: Tuple[int, int] = (1242, 375),
    textured: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Renders a synchronized stereo image pair at `image_size` (width, height).
    When `textured=False`, returns uniform flat frames so SGBM produces zero
    valid disparity pixels.
    """
    w_full, h_full = image_size
    if not textured:
        flat = np.full((h_full, w_full, 3), 128, dtype=np.uint8)
        return flat.copy(), flat.copy()

    scale_x = w_full / 640.0
    scale_y = h_full / 192.0

    rng = np.random.default_rng(seed)
    left_img = rng.integers(30, 85, size=(h_full, w_full, 3), dtype=np.uint8)
    left_img = cv2.GaussianBlur(left_img, (5, 5), 0)
    right_img = left_img.copy()

    # Sort ascending by disparity so closer targets occlude farther ones
    for idx, (box_640, disp_640) in enumerate(
        sorted(targets_640, key=lambda item: item[1])
    ):
        x1 = int(round(box_640[0] * scale_x))
        y1 = int(round(box_640[1] * scale_y))
        x2 = int(round(box_640[2] * scale_x))
        y2 = int(round(box_640[3] * scale_y))
        disp_full = int(round(disp_640 * scale_x))

        patch_rng = np.random.default_rng(seed * 31 + idx)
        patch = patch_rng.integers(
            80, 235, size=(y2 - y1, x2 - x1, 3), dtype=np.uint8
        )
        patch[::8, :, :] = 245
        patch[:, ::12, :] = 35

        left_img[y1:y2, x1:x2] = patch

        rx1 = max(0, x1 - disp_full)
        rx2 = max(0, x2 - disp_full)
        if rx2 > rx1:
            right_img[y1:y2, rx1:rx2] = patch[:, : (rx2 - rx1)]

    return left_img, right_img


def build_stereo_dataset(
    base_dir: Path,
    dataset_name: str,
    frame_specs: List[List[Tuple[Tuple[int, int, int, int], int]]],
    fps: float = 10.0,
    write_left_timestamps: bool = True,
    write_right_timestamps: bool = True,
    image_size: Tuple[int, int] = (1242, 375),
    textured: bool = True,
) -> Tuple[Path, Path, Path]:
    """
    Creates a KITTI-structured stereo dataset on disk and returns
    (left_data_dir, right_data_dir, calib_file_path).
    """
    dataset_root = base_dir / dataset_name
    left_dir = dataset_root / "image_02" / "data"
    right_dir = dataset_root / "image_03" / "data"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    calib_path = dataset_root / "calib_cam_to_cam.txt"
    calib_text = build_kitti_calib_text(
        width=image_size[0], height=image_size[1]
    )
    calib_path.write_text(calib_text, encoding="utf-8")

    start_epoch = 1794335400.0
    ts_lines: List[str] = []

    for idx, targets in enumerate(frame_specs):
        left_img, right_img = render_synthetic_stereo_pair(
            targets_640=targets,
            seed=100 + idx,
            image_size=image_size,
            textured=textured,
        )
        fname = f"{idx:010d}.png"
        cv2.imwrite(str(left_dir / fname), left_img)
        cv2.imwrite(str(right_dir / fname), right_img)

        t_sec = start_epoch + idx * (1.0 / fps)
        dt = datetime.fromtimestamp(t_sec, tz=timezone.utc)
        ts_lines.append(dt.strftime("%Y-%m-%d %H:%M:%S.%f") + "000")

    ts_payload = "\n".join(ts_lines) + "\n"
    if write_left_timestamps:
        (left_dir.parent / "timestamps.txt").write_text(
            ts_payload, encoding="utf-8"
        )
    if write_right_timestamps:
        (right_dir.parent / "timestamps.txt").write_text(
            ts_payload, encoding="utf-8"
        )

    return left_dir, right_dir, calib_path


def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    """Reads all records from a generated WarningEventLogger CSV file."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def create_scripted_detector_class(
    detections_per_frame: List[List[BoundingBox2D]],
    fail_on_frame: Optional[int] = None,
):
    """
    Mock a lightweight YOLOVehicleDetector execution that enforces the
    (192, 640, 3) input shape contract while executing real downstream
    subsystems.
    """

    class ScriptedYOLODetector:
        def __init__(
            self, weights_path: str, conf_threshold: float = 0.10
        ) -> None:
            self.weights_path = weights_path
            self.conf_threshold = conf_threshold
            self.device = "cpu"
            self._call_idx = 0

        def detect(self, frame: np.ndarray) -> List[BoundingBox2D]:
            assert isinstance(frame, np.ndarray)
            assert frame.shape == (192, 640, 3)
            if fail_on_frame is not None and self._call_idx == fail_on_frame:
                raise RuntimeError(
                    f"Simulated inference crash at frame {self._call_idx}"
                )
            out = (
                detections_per_frame[self._call_idx]
                if self._call_idx < len(detections_per_frame)
                else []
            )
            self._call_idx += 1
            return out

    return ScriptedYOLODetector


# -----------------------------------------------------------------------------
# Global Isolation & Headless Display Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Isolates Warning Logs output to `tmp_path` and resets tracker state
    while preserving access to the production `parameters_config.yaml`.
    """
    SingleTrack._confirmed_count = 0
    monkeypatch.setattr(app_main, "DEFAULT_CONFIG_PATH", REAL_DEFAULT_CONFIG)
    monkeypatch.setattr(
        logger_mod, "__file__", str(tmp_path / "src" / "display" / "logger.py")
    )


@pytest.fixture
def headless_cv2(monkeypatch: pytest.MonkeyPatch) -> List[np.ndarray]:
    """Captures rendered composite views without opening native GUI windows."""
    rendered_views: List[np.ndarray] = []
    monkeypatch.setattr("cv2.namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "cv2.imshow", lambda win_name, img: rendered_views.append(img.copy())
    )
    monkeypatch.setattr("cv2.waitKey", lambda delay: -1)
    monkeypatch.setattr("cv2.destroyAllWindows", lambda: None)
    return rendered_views


# -----------------------------------------------------------------------------
# Group A: Startup, CLI & Configuration Integration (IT-SYS-01..06)
# -----------------------------------------------------------------------------

def test_IT_SYS_01_clear_corridor_nominal_flow_no_false_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-01 Expected Behaviors:
      - Runs full pipeline on an 8-frame sequence with peripheral
        adjacent-lane traffic.
      - Renders composite frames of shape (318, 1280, 3) with
        'Travel Corridor: CLEAR'.
      - Suppresses non-warning frames and creates no 'Warning Logs' folder.
    """
    adj_box = (470, 75, 550, 145)
    frame_specs = [[(adj_box, 10)] for _ in range(8)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.92, box=adj_box
    )
    detections_script = [[det] for _ in range(8)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "sample_01", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 8
    last_view = headless_cv2[-1]
    assert last_view.shape == (318, 1280, 3)
    assert last_view.dtype == np.uint8

    cipv_roi = last_view[199:275, 14:290]
    green_pixels = (
        (cipv_roi[:, :, 1] > 180)
        & (cipv_roi[:, :, 0] < 60)
        & (cipv_roi[:, :, 2] < 60)
    )
    assert np.any(green_pixels)
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_02_custom_json_config_and_epipolar_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-02 Expected Behaviors:
      - Loads custom JSON profile via --config.
      - Applies raised dist_high_m=22.0 threshold and enables epipolar
        scanlines across both feeds.
    """
    custom_cfg_path = tmp_path / "custom_config.json"
    custom_cfg = {
        "camera": {
            "fps": 10.0,
            "fx_native": 718.856,
            "cx_native": 607.1928,
            "baseline_m": 0.54,
            "reference_width": 1242.0,
        },
        "detector": {
            "weights_path": "models/yolo_weights_2.pt",
            "conf_threshold": 0.10,
        },
        "tracker": {
            "high_thresh": 0.45,
            "low_thresh": 0.10,
            "match_thresh": 0.70,
            "max_lost_frames": 15,
        },
        "depth": {
            "contact_patch_ratio": 0.30,
            "min_depth_m": 1.5,
            "max_depth_m": 80.0,
        },
        "lane_filter": {
            "lane_width_m": 3.60,
            "lateral_offset_m": 0.0,
        },
        "kinematics": {
            "window_size": 6,
            "min_samples": 3,
            "max_ttc": 12.0,
            "max_jump_m": 2.5,
            "closing_thresh_mps": 0.15,
        },
        "policy": {
            "ttc_high_s": 5.0,
            "ttc_medium_s": 7.0,
            "ttc_low_s": 10.0,
            "dist_high_m": 22.0,
            "dist_medium_m": 26.0,
            "dist_low_m": 30.0,
            "closing_threshold_mps": 0.15,
        },
        "warning_engine": {
            "min_activation_frames": 2,
            "min_deescalation_frames": 2,
            "hold_duration_sec": 0.50,
            "enable_audio_alerts": False,
        },
        "display": {
            "window_name": "VFCWS Custom JSON Test",
            "show_epipolar": True,
        },
    }
    custom_cfg_path.write_text(json.dumps(custom_cfg), encoding="utf-8")

    box = (270, 70, 370, 150)
    frame_specs = [[(box, 10)] for _ in range(4)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.92, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "json_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(custom_cfg_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    view = headless_cv2[-1]
    assert tuple(view[48, 900]) == (0, 255, 0)

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_json_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert any(r["warning_level"] == "CRITICAL" for r in rows)


def test_IT_SYS_03_missing_camera_directory_early_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    IT-SYS-03 Expected Behaviors:
      - Prints '[ERROR] Directory not found.' and exits cleanly without
        creating logs or windows.
    """
    missing_left = tmp_path / "does_not_exist_left"
    missing_right = tmp_path / "does_not_exist_right"

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(missing_left),
            "--right", str(missing_right),
        ],
    )

    app_main.main()

    captured = capsys.readouterr()
    assert "[ERROR] Directory not found." in captured.out
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_04_missing_or_omitted_calibration_file_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    IT-SYS-04 Expected Behaviors:
      - Non-existent --calib path logs '[ERROR] Calibration file not found.'
        and returns cleanly.
      - Omitted --calib flag (None) raises ValueError in
        StereoFramePreprocessor.
    """
    box = (270, 70, 370, 150)
    left_dir, right_dir, _ = build_stereo_dataset(
        tmp_path, "calib_check", [[(box, 10)]]
    )
    missing_calib = tmp_path / "nonexistent_calib.txt"

    # 1. Explicit non-existent --calib file -> clean early exit
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(missing_calib),
        ],
    )
    app_main.main()
    captured = capsys.readouterr()
    assert "[ERROR] Calibration file not found." in captured.out

    # 2. Omitted --calib flag -> preprocessor requires non-empty path
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--left", str(left_dir), "--right", str(right_dir)],
    )
    with pytest.raises(ValueError, match="calib_file_path must be provided"):
        app_main.main()


def test_IT_SYS_05_missing_or_malformed_config_file_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    IT-SYS-05 Expected Behaviors:
      - Raises FileNotFoundError for missing config file.
      - Raises ValueError for unsupported .txt format or non-dictionary root
        structure.
    """
    box = (270, 70, 370, 150)
    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "cfg_err", [[(box, 10)]]
    )

    # 1. Missing config file
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(tmp_path / "missing.yaml"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        app_main.main()

    # 2. Unsupported .txt extension
    bad_ext = tmp_path / "config.txt"
    bad_ext.write_text("fps: 10.0\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(bad_ext),
        ],
    )
    with pytest.raises(ValueError, match="Unsupported configuration format"):
        app_main.main()

    # 3. Non-mapping YAML root (list instead of dict)
    bad_root = tmp_path / "list_root.yaml"
    bad_root.write_text("- item1\n- item2\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(bad_root),
        ],
    )
    with pytest.raises(ValueError, match="Root must be a key-value mapping"):
        app_main.main()


def test_IT_SYS_06_missing_required_config_key_and_missing_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    IT-SYS-06 Expected Behaviors:
      - Missing required parameter 'camera.fps' raises KeyError.
      - Non-existent detector weights file raises FileNotFoundError.
    """
    box = (270, 70, 370, 150)
    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "key_err", [[(box, 10)]]
    )

    # 1. Missing required key camera.fps
    incomplete_cfg = tmp_path / "incomplete.yaml"
    incomplete_cfg.write_text(
        "camera:\n  fx_native: 718.856\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(incomplete_cfg),
        ],
    )
    with pytest.raises(KeyError, match="camera.fps"):
        app_main.main()

    # 2. Missing YOLO weights file
    missing_pt = tmp_path / "nonexistent_model.pt"
    missing_weights_cfg = tmp_path / "missing_weights.yaml"
    missing_weights_cfg.write_text(
        "camera:\n"
        "  fps: 10.0\n"
        "  fx_native: 718.856\n"
        "  cx_native: 607.1928\n"
        "  baseline_m: 0.54\n"
        "  reference_width: 1242.0\n"
        "detector:\n"
        f'  weights_path: "{missing_pt}"\n'
        "  conf_threshold: 0.10\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
            "--config", str(missing_weights_cfg),
        ],
    )
    with pytest.raises(
        FileNotFoundError, match="Model weights file not found"
    ):
        app_main.main()


# -----------------------------------------------------------------------------
# Group B: Ingestion, Synchronization & Preprocessing (IT-SYS-07..11)
# -----------------------------------------------------------------------------

def test_IT_SYS_07_missing_left_timestamps_companion_mirroring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-07 Expected Behaviors:
      - Mirrors timestamps from right channel when left timestamps.txt is
        absent.
      - Preserves wall-clock UTC ISO-8601 timestamps in generated CSV logs.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(4)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path,
        "mirror_ts_seq",
        frame_specs,
        write_left_timestamps=False,
        write_right_timestamps=True,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 4
    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_mirror_ts_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert rows[1]["timestamp_iso"].endswith("+00:00")


def test_IT_SYS_08_both_channels_missing_timestamps_nominal_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-08 Expected Behaviors:
      - Synthesizes timestamps at nominal 10.0 FPS when neither channel has
        timestamps.txt.
      - Formats relative timestamps as '+<seconds>.3fs' in the CSV log.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(4)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path,
        "synth_ts_seq",
        frame_specs,
        write_left_timestamps=False,
        write_right_timestamps=False,
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_synth_ts_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert rows[0]["timestamp_iso"] == "+0.100s"
    assert rows[1]["timestamp_iso"] == "+0.200s"


def test_IT_SYS_09_temporal_skew_and_dropped_frame_pair_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-09 Expected Behaviors:
      - Drops unmatched left frame when right channel skips a frame
        (> 30 ms skew).
      - Processes remaining 4 temporally synchronized stereo pairs cleanly.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "skew_seq", frame_specs
    )

    # Remove frame 0000000001 from right channel and its timestamp line
    (right_dir / "0000000001.png").unlink()
    right_ts_file = right_dir.parent / "timestamps.txt"
    lines = right_ts_file.read_text(encoding="utf-8").splitlines()
    del lines[1]
    right_ts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 4


def test_IT_SYS_10_corrupted_image_frame_graceful_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    IT-SYS-10 Expected Behaviors:
      - Logs '[ERROR] Corrupted image file at index 3. Skipping.' when
        encountering an unreadable image.
      - Exits main loop gracefully while flushing and closing CSV logs.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(5)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "corrupt_seq", frame_specs
    )
    (left_dir / "0000000003.png").write_bytes(b"NOT_A_VALID_PNG_FILE")

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    captured = capsys.readouterr()
    assert "[ERROR] Corrupted image file at index 3. Skipping." in captured.out
    assert len(headless_cv2) == 3

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_corrupt_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    assert len(read_csv_rows(log_files[0])) == 2


def test_IT_SYS_11_non_standard_hd_resolution_dynamic_intrinsic_scaling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-11 Expected Behaviors:
      - Rectifies and resizes 1920x1080 input images to (640, 192) and scales
        focal length proportionally.
      - Recovers accurate ~9.5 m metric depth (<= 10.0 m) and triggers
        CRITICAL warning.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 21)] for _ in range(4)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "hd_1080p_seq", frame_specs, image_size=(1920, 1080)
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_hd_1080p_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert rows[1]["warning_level"] == "CRITICAL"
    assert abs(float(rows[1]["distance_z_m"]) - 9.53) < 0.5


# -----------------------------------------------------------------------------
# Group C: Perception & Multi-Object Tracking Continuity (IT-SYS-12..15)
# -----------------------------------------------------------------------------

def test_IT_SYS_12_null_or_blank_detector_weights_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-12 Expected Behaviors:
      - Rejects null or blank detector.weights_path at startup with
        ValueError.
      - Fails fast before rendering any display frames or creating log
        files.
    """
    box = (265, 70, 375, 155)
    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "null_det_seq", [[(box, 20)] for _ in range(4)]
    )

    base_yaml = REAL_DEFAULT_CONFIG.read_text(encoding="utf-8")

    for idx, invalid_val in enumerate(("null", '""')):
        cfg_path = tmp_path / f"invalid_weights_{idx}.yaml"
        cfg_path.write_text(
            base_yaml.replace(
                'weights_path: "models/yolo_weights_2.pt"',
                f"weights_path: {invalid_val}",
            ),
            encoding="utf-8",
        )

        monkeypatch.setattr(
            "sys.argv",
            [
                "main.py",
                "--left", str(left_dir),
                "--right", str(right_dir),
                "--calib", str(calib_path),
                "--config", str(cfg_path),
            ],
        )

        with pytest.raises(
            ValueError,
            match="Missing required 'detector.weights_path'",
        ):
            app_main.main()

    assert len(headless_cv2) == 0
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_13_single_frame_false_positive_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-13 Expected Behaviors:
      - Rejects single-frame transient false-positive detection via
        min_confirm_hits=2.
      - Prevents false CIPV designation, false alerts, and empty log files.
    """
    ghost_box = (265, 70, 375, 155)
    frame_specs = [[(ghost_box, 22)] for _ in range(6)]
    ghost_det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.88, box=ghost_box
    )
    detections_script = [[], [], [ghost_det], [], [], []]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "fp_reject_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 6
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_14_bytetrack_two_stage_low_confidence_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-14 Expected Behaviors:
      - Preserves persistent track_id=1 when detection confidence drops from
        0.92 into the ByteTrack Stage-2 low-confidence band (0.10..0.45).
    """
    box = (265, 70, 375, 155)
    disp_schedule = [12, 13, 14, 15, 17, 19]
    frame_specs = [[(box, d)] for d in disp_schedule]
    confs = [0.92, 0.90, 0.88, 0.25, 0.22, 0.20]
    detections_script = [
        [BoundingBox2D(class_id=0, class_name="Car", confidence=c, box=box)]
        for c in confs
    ]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "low_conf_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_low_conf_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    active_ids = {r["track_id"] for r in rows if r["track_id"]}
    assert active_ids == {"1"}
    assert "TARGET_HANDOVER" not in [r["transition_type"] for r in rows]


def test_IT_SYS_15_extended_occlusion_purges_track_and_assigns_new_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-15 Expected Behaviors:
      - Purges track_id=1 after > 15 missed frames (max_lost_frames=15) and
        assigns track_id=2 when the vehicle reappears.
    """
    box = (265, 70, 375, 155)
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )

    detections_script = (
        [[det]] * 3
        + [[]] * 17
        + [[det]] * 3
    )
    frame_specs = [[(box, 22)] for _ in range(len(detections_script))]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "reid_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_reid_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    set_rows = [r for r in rows if r["transition_type"] == "SET"]
    assert len(set_rows) == 2
    assert set_rows[0]["track_id"] == "1"
    assert set_rows[1]["track_id"] == "2"


# -----------------------------------------------------------------------------
# Group D: Stereo Depth & In-Lane Corridor Filtering (IT-SYS-16 through 19)
# -----------------------------------------------------------------------------

def test_IT_SYS_16_multi_vehicle_cipv_and_secondary_cards_rendering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-16 Expected Behaviors:
      - Highlights only the single in-lane CIPV with a red outer bounding box.
      - Renders adjacent-lane secondary vehicle cards to the right of the
        divider (x >= 296).
    """
    cipv_box = (275, 72, 355, 145)
    left_adj_box = (40, 75, 130, 145)
    right_adj_box = (490, 75, 580, 145)

    frame_specs = [
        [(cipv_box, 15), (left_adj_box, 12), (right_adj_box, 11)]
        for _ in range(4)
    ]
    dets = [
        BoundingBox2D(
            class_id=0, class_name="Car", confidence=0.94, box=cipv_box
        ),
        BoundingBox2D(
            class_id=1, class_name="Van", confidence=0.90, box=left_adj_box
        ),
        BoundingBox2D(
            class_id=2, class_name="Truck", confidence=0.89, box=right_adj_box
        ),
    ]
    detections_script = [dets for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "multi_veh_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    view = headless_cv2[-1]
    cipv_roi = view[68:150, 270:360]
    assert np.any(np.all(cipv_roi == (0, 0, 255), axis=-1))

    left_adj_roi = view[70:150, 35:135]
    assert not np.any(np.all(left_adj_roi == (0, 0, 255), axis=-1))

    secondary_panel_roi = view[199:275, 310:660]
    assert np.any(secondary_panel_roi > 40)


def test_IT_SYS_17_long_range_corridor_taper_excludes_curved_road_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-17 Expected Behaviors:
      - Progressive corridor taper above 20.0 m excludes vehicle at Z=50.0 m
        with lateral inner edge at x=1.37 m (outside tapered 1.60 m width).
    """
    edge_box = (323, 85, 335, 110)
    frame_specs = [[(edge_box, 4)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.90, box=edge_box
    )
    detections_script = [[det] for _ in range(5)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "taper_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 5
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_18_in_column_foreground_occlusion_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-18 Expected Behaviors:
      - Masks foreground box when estimating depth of occluded background
        vehicle.
      - Selects closer foreground vehicle (larger y2) as the exclusive CIPV.
    """
    far_box = (275, 55, 365, 130)
    near_box = (265, 95, 375, 160)

    frame_specs = [[(far_box, 10), (near_box, 20)] for _ in range(4)]
    dets = [
        BoundingBox2D(
            class_id=0, class_name="Car", confidence=0.88, box=far_box
        ),
        BoundingBox2D(
            class_id=0, class_name="Car", confidence=0.95, box=near_box
        ),
    ]
    detections_script = [dets for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "occlusion_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_occlusion_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert rows[1]["track_id"] == "2"
    assert abs(float(rows[1]["distance_z_m"]) - 10.0) < 0.8


def test_IT_SYS_19_untextured_invalid_disparity_graceful_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-19 Expected Behaviors:
      - Untextured zero-disparity stereo frames yield no valid SGBM pixels
        (z_m=None).
      - Downstream relevance filter, kinematics, and display handle z_m=None
        without errors or false warnings.
    """
    box = (270, 70, 370, 150)
    frame_specs = [[(box, 12)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.90, box=box
    )
    detections_script = [[det] for _ in range(5)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "untextured_seq", frame_specs, textured=False
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 5
    assert not (tmp_path / "Warning Logs").exists()


# -----------------------------------------------------------------------------
# Group E: Kinematics, Risk Policy & Warning Lifecycle (IT-SYS-20 through 25)
# -----------------------------------------------------------------------------

def test_IT_SYS_20_speed_matched_and_opening_headway_no_false_ttc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-20 Expected Behaviors:
      - Speed-matched following and opening headway (v_rel >= -0.15 m/s) at
        safe range (> 20 m) withhold TTC and produce zero false warnings.
    """
    box = (270, 70, 370, 150)
    disp_schedule = [9, 9, 9, 8, 8, 7, 7, 7]
    frame_specs = [[(box, d)] for d in disp_schedule]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.93, box=box
    )
    detections_script = [[det] for _ in disp_schedule]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "opening_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 8
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_21_stationary_close_obstacle_distance_criteria_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-21 Expected Behaviors:
      - Stationary in-lane vehicle at Z=8.0 m (v_rel=0.0 m/s, ttc=None)
        triggers CRITICAL warning via distance threshold (dist_high_m=10.0 m).
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 25)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(5)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "static_close_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_static_close_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert rows[1]["transition_type"] == "SET"
    assert rows[1]["warning_level"] == "CRITICAL"
    assert rows[1]["ttc_seconds"] == ""


def test_IT_SYS_22_single_frame_depth_spike_outlier_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-22 Expected Behaviors:
      - Rejects single-frame depth jump spike (22.2 m -> 8.0 m -> 22.2 m) via
        median residual gating and 2-frame debounce without firing alerts.
    """
    box = (270, 70, 370, 150)
    disp_schedule = [9, 9, 9, 9, 25, 9, 9]
    frame_specs = [[(box, d)] for d in disp_schedule]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.93, box=box
    )
    detections_script = [[det] for _ in disp_schedule]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "spike_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(headless_cv2) == 7
    assert not (tmp_path / "Warning Logs").exists()


def test_IT_SYS_23_closing_headway_full_lifecycle_and_csv_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-23 Expected Behaviors:
      - Executes complete closing approach (18.2 m -> 9.5 m) followed by
        separation (9.5 m -> 25.0 m).
      - Logs PRE_SET, SET, ESCALATED (CRITICAL), DE_ESCALATED, and CLEARED
        transitions sequentially to CSV.
    """
    in_lane_box = (270, 70, 370, 150)
    disp_schedule = [
        11, 11, 11,
        14, 15,
        18, 21, 21,
        15, 15, 15,
        11, 11, 11,
        8, 8, 8, 8, 8, 8, 8,
    ]
    frame_specs = [[(in_lane_box, d)] for d in disp_schedule]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=in_lane_box
    )
    detections_script = [[det] for _ in disp_schedule]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "sample_03", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_sample_03_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    transitions = [r["transition_type"] for r in rows]
    levels = [r["warning_level"] for r in rows]

    assert transitions[0] == "PRE_SET"
    assert transitions[1] == "SET"
    assert "ESCALATED" in transitions
    assert "CRITICAL" in levels
    assert "DE_ESCALATED" in transitions
    assert transitions[-1] == "CLEARED"
    assert levels[-1] == "NONE"


def test_IT_SYS_24_multi_vehicle_cut_in_cipv_handover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-24 Expected Behaviors:
      - Reassigns CIPV when a closer vehicle cuts into the ego lane.
      - Moves red outer highlight box to the new CIPV and logs
        TARGET_HANDOVER.
    """
    lead_box = (275, 72, 345, 132)
    cutin_box = (260, 75, 380, 160)

    frame_specs = [
        [(lead_box, 15)],
        [(lead_box, 15)],
        [(lead_box, 15)],
        [(lead_box, 15)],
        [(lead_box, 15), (cutin_box, 20)],
        [(lead_box, 15), (cutin_box, 20)],
        [(lead_box, 15), (cutin_box, 20)],
    ]
    det_lead = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.90, box=lead_box
    )
    det_cutin = BoundingBox2D(
        class_id=2, class_name="Truck", confidence=0.94, box=cutin_box
    )
    detections_script = [
        [det_lead],
        [det_lead],
        [det_lead],
        [det_lead],
        [det_lead, det_cutin],
        [det_lead, det_cutin],
        [det_lead, det_cutin],
    ]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "cutin_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_cutin_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    handovers = [r for r in rows if r["transition_type"] == "TARGET_HANDOVER"]
    assert len(handovers) == 1
    assert handovers[0]["track_id"] == "2"

    final_view = headless_cv2[-1]
    cutin_border_roi = final_view[70:165, 255:385]
    assert np.any(np.all(cutin_border_roi == (0, 0, 255), axis=-1))


def test_IT_SYS_25_momentary_target_dropout_warning_latching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-25 Expected Behaviors:
      - Latches active CRITICAL warning across brief target dropout
        (< 0.50 s hold).
      - Logs LATCHED rows under transitions_only mode and logs CLEARED after
        hold expires.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(11)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det]] * 4 + [[]] * 7

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "latch_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_latch_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    transitions = [r["transition_type"] for r in read_csv_rows(log_files[0])]
    assert "LATCHED" in transitions
    assert transitions[-1] == "CLEARED"


# -----------------------------------------------------------------------------
# Group F: Logging Persistence, Controls & Fault Recovery (IT-SYS-26..28)
# -----------------------------------------------------------------------------

def test_IT_SYS_26_consecutive_runs_increment_run_counter_without_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless_cv2: List[np.ndarray],
) -> None:
    """
    IT-SYS-26 Expected Behaviors:
      - Creates run_0001 on first run and run_0002 on second run for the same
        dataset.
      - Preserves both CSV files intact without overwriting prior logs.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(4)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(4)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "repeat_seq", frame_specs
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    for _ in range(2):
        SingleTrack._confirmed_count = 0
        with patch.object(
            app_main,
            "YOLOVehicleDetector",
            create_scripted_detector_class(detections_script),
        ):
            app_main.main()

    log_dir = tmp_path / "Warning Logs"
    run1_files = list(log_dir.glob("log_repeat_seq_run_0001_*.csv"))
    run2_files = list(log_dir.glob("log_repeat_seq_run_0002_*.csv"))
    assert len(run1_files) == 1
    assert len(run2_files) == 1
    assert len(read_csv_rows(run1_files[0])) >= 2
    assert len(read_csv_rows(run2_files[0])) >= 2


def test_IT_SYS_27_interactive_pause_toggle_and_early_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    IT-SYS-27 Expected Behaviors:
      - Space pauses stream ingestion while rendering the held frame.
      - 'e' toggles horizontal epipolar scanlines on the held frame.
      - 'q' terminates the playback loop early and closes logs and windows.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(6)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(6)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "interactive_seq", frame_specs
    )

    key_sequence = iter([-1, -1, ord(" "), ord("e"), ord("q")])
    rendered_views: List[np.ndarray] = []
    destroy_calls: List[bool] = []

    monkeypatch.setattr("cv2.namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "cv2.imshow", lambda win, img: rendered_views.append(img.copy())
    )
    monkeypatch.setattr(
        "cv2.waitKey", lambda delay: next(key_sequence, ord("q"))
    )
    monkeypatch.setattr(
        "cv2.destroyAllWindows", lambda: destroy_calls.append(True)
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with patch.object(
        app_main,
        "YOLOVehicleDetector",
        create_scripted_detector_class(detections_script),
    ):
        app_main.main()

    assert len(rendered_views) == 5
    assert tuple(rendered_views[-1][48, 900]) == (0, 255, 0)
    assert len(destroy_calls) == 1
    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_interactive_seq_run_0001_*.csv"))
    assert len(log_files) == 1


def test_IT_SYS_28_runtime_exception_guarantees_resource_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    IT-SYS-28 Expected Behaviors:
      - Guarantees warning_logger.close() and cv2.destroyAllWindows() execute
        via finally block when an unhandled RuntimeError occurs mid-stream.
    """
    box = (265, 70, 375, 155)
    frame_specs = [[(box, 22)] for _ in range(5)]
    det = BoundingBox2D(
        class_id=0, class_name="Car", confidence=0.95, box=box
    )
    detections_script = [[det] for _ in range(5)]

    left_dir, right_dir, calib_path = build_stereo_dataset(
        tmp_path, "crash_cleanup_seq", frame_specs
    )

    destroy_calls: List[bool] = []
    monkeypatch.setattr("cv2.namedWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.imshow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.waitKey", lambda delay: -1)
    monkeypatch.setattr(
        "cv2.destroyAllWindows", lambda: destroy_calls.append(True)
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left", str(left_dir),
            "--right", str(right_dir),
            "--calib", str(calib_path),
        ],
    )

    with (
        patch.object(
            app_main,
            "YOLOVehicleDetector",
            create_scripted_detector_class(detections_script, fail_on_frame=3),
        ),
        pytest.raises(
            RuntimeError, match="Simulated inference crash at frame 3"
        ),
    ):
        app_main.main()

    assert len(destroy_calls) == 1
    log_dir = tmp_path / "Warning Logs"
    log_files = list(log_dir.glob("log_crash_cleanup_seq_run_0001_*.csv"))
    assert len(log_files) == 1
    rows = read_csv_rows(log_files[0])
    assert len(rows) == 2
    assert rows[1]["transition_type"] == "SET"
