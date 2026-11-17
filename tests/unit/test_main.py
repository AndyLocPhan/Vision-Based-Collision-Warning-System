"""
Unit Test for main.py Pipeline Controller.

"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

import main as app_main


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def full_config_dict() -> Dict[str, Any]:
    """Provides a complete configuration dictionary matching parameters_config.yaml."""
    return {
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
        "display": {
            "window_name": "VFCWS - Forward Collision Warning System",
            "show_epipolar": False,
        },
    }


@pytest.fixture
def mock_config_manager(full_config_dict: Dict[str, Any]) -> MagicMock:
    """Creates a mocked ConfigManager populated with full_config_dict."""
    cfg_mgr = MagicMock()
    cfg_mgr.camera = full_config_dict["camera"]
    cfg_mgr.detector = full_config_dict["detector"]
    cfg_mgr.tracker = full_config_dict["tracker"]
    cfg_mgr.depth = full_config_dict["depth"]
    cfg_mgr.lane_filter = full_config_dict["lane_filter"]
    cfg_mgr.kinematics = full_config_dict["kinematics"]
    cfg_mgr.display = full_config_dict["display"]
    cfg_mgr.get_policy_config.return_value = MagicMock(name="TtcPolicyConfig")
    cfg_mgr.get_warning_engine_config.return_value = MagicMock(
        name="WarningEngineConfig")
    return cfg_mgr


@pytest.fixture
def stereo_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Creates valid temporary left and right camera directories."""
    left_dir = tmp_path / "sample_03" / "image_02" / "data"
    right_dir = tmp_path / "sample_03" / "image_03" / "data"
    left_dir.mkdir(parents=True)
    right_dir.mkdir(parents=True)
    return left_dir, right_dir


# -----------------------------------------------------------------------------
# Unit Tests (UT-MAIN-01 through UT-MAIN-10)
# -----------------------------------------------------------------------------

def test_UT_MAIN_01_get_required_param_retrieval_and_missing_key() -> None:
    """
    UT-MAIN-01 Expected Behaviors:
      - Returns parameter value when key exists in section dictionary.
      - Raises KeyError with descriptive message when required key is missing.
    """
    camera_section = {"fps": 10.0, "baseline_m": 0.54}

    assert app_main.get_required_param(camera_section, "camera", "fps") == 10.0
    assert app_main.get_required_param(
        camera_section, "camera", "baseline_m") == 0.54

    with pytest.raises(KeyError) as exc_info:
        app_main.get_required_param(camera_section, "camera", "fx_native")

    assert "Missing required parameter 'camera.fx_native' in configuration file." in str(
        exc_info.value
    )


def test_UT_MAIN_02_parse_arguments_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    UT-MAIN-02 Expected Behaviors:
      - Parses --left and --right arguments.
      - Defaults --config to src/config/parameters_config.yaml and --calib to None.
      - Accepts explicit --calib and --config overrides.
      - Exits with SystemExit when required arguments are missing.
    """
    # 1. Default optional arguments
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--left", "data/left", "--right", "data/right"],
    )
    args_default = app_main.parse_arguments()
    assert args_default.left == "data/left"
    assert args_default.right == "data/right"
    assert args_default.calib is None
    assert args_default.config == str(app_main.DEFAULT_CONFIG_PATH)
    assert args_default.config.endswith("parameters_config.yaml")

    # 2. Custom --calib and --config paths
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--left",
            "data/left",
            "--right",
            "data/right",
            "--calib",
            "data/calib.txt",
            "--config",
            "configs/custom.yaml",
        ],
    )
    args_custom = app_main.parse_arguments()
    assert args_custom.calib == "data/calib.txt"
    assert args_custom.config == "configs/custom.yaml"

    # 3. Missing required --right argument raises SystemExit
    monkeypatch.setattr("sys.argv", ["main.py", "--left", "data/left"])
    with pytest.raises(SystemExit):
        app_main.parse_arguments()


def test_UT_MAIN_03_missing_input_directories_early_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    UT-MAIN-03 Expected Behaviors:
      - Prints '[ERROR] Directory not found.' with resolved paths.
      - Exits main() early without instantiating ConfigManager or StereoFrameLoader.
    """
    missing_left = tmp_path / "missing_left"
    missing_right = tmp_path / "missing_right"

    mock_args = SimpleNamespace(
        left=str(missing_left),
        right=str(missing_right),
        calib=None,
        config="src/config/parameters_config.yaml",
    )

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager") as mock_cfg_cls,
        patch.object(app_main, "StereoFrameLoader") as mock_loader_cls,
    ):
        app_main.main()

    captured = capsys.readouterr()
    assert "[ERROR] Directory not found." in captured.out
    assert str(missing_left.resolve()) in captured.out
    assert str(missing_right.resolve()) in captured.out
    mock_cfg_cls.assert_not_called()
    mock_loader_cls.assert_not_called()


def test_UT_MAIN_04_missing_calibration_file_early_exit(
    stereo_dirs: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    UT-MAIN-04 Expected Behaviors:
      - Prints '[ERROR] Calibration file not found.' with the resolved calibration file path.
      - Exits main() early without instantiating ConfigManager or StereoFrameLoader.
    """
    left_dir, right_dir = stereo_dirs
    missing_calib = tmp_path / "missing_calib_cam_to_cam.txt"

    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=str(missing_calib),
        config="src/config/parameters_config.yaml",
    )

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager") as mock_cfg_cls,
        patch.object(app_main, "StereoFrameLoader") as mock_loader_cls,
    ):
        app_main.main()

    captured = capsys.readouterr()
    assert "[ERROR] Calibration file not found." in captured.out
    assert str(missing_calib.resolve()) in captured.out
    mock_cfg_cls.assert_not_called()
    mock_loader_cls.assert_not_called()


def test_UT_MAIN_05_configuration_propagation_to_subsystems(
    stereo_dirs: tuple[Path, Path],
    tmp_path: Path,
    mock_config_manager: MagicMock,
) -> None:
    """
    UT-MAIN-05 Expected Behaviors:
      - Passes exact YAML configuration parameters to loader, detector, tracker,
        kinematics calculator, warning policy/engine, logger, and display.
    """
    left_dir, right_dir = stereo_dirs
    calib_file = tmp_path / "calib_cam_to_cam.txt"
    calib_file.touch()

    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=str(calib_file),
        config="custom_config.yaml",
    )

    mock_loader = MagicMock()
    mock_loader.get_next_frame.return_value = None  # Immediate stream end after setup
    mock_preproc = MagicMock(fx=None, baseline=None, calib_data={})
    mock_display = MagicMock()
    mock_display.paused = False

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager", return_value=mock_config_manager) as mock_cfg_cls,
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader) as mock_loader_cls,
        patch.object(
            app_main, "StereoFramePreprocessor", return_value=mock_preproc
        ) as mock_preproc_cls,
        patch.object(app_main, "YOLOVehicleDetector") as mock_det_cls,
        patch.object(app_main, "ByteVehicleTracker") as mock_trk_cls,
        patch.object(app_main, "KinematicsCalculator") as mock_kin_cls,
        patch.object(app_main, "TtcDistanceWarningPolicy") as mock_pol_cls,
        patch.object(app_main, "RuleBaseWarningEngine") as mock_eng_cls,
        patch.object(app_main, "WarningEventLogger") as mock_log_cls,
        patch.object(app_main, "StereoDisplay", return_value=mock_display) as mock_disp_cls,
    ):
        app_main.main()

    mock_cfg_cls.assert_called_once_with(config_path="custom_config.yaml")
    mock_loader_cls.assert_called_once_with(
        str(left_dir), str(right_dir), fps=10.0)
    mock_preproc_cls.assert_called_once_with(calib_file_path=str(calib_file))
    mock_det_cls.assert_called_once_with(
        weights_path="models/yolo_weights_2.pt", conf_threshold=0.10
    )
    mock_trk_cls.assert_called_once_with(
        high_thresh=0.45, low_thresh=0.10, match_thresh=0.70, max_lost_frames=15
    )
    mock_kin_cls.assert_called_once_with(
        window_size=6,
        min_samples=3,
        max_ttc=12.0,
        max_jump_m=2.5,
        closing_thresh_mps=0.15,
    )
    mock_pol_cls.assert_called_once_with(
        mock_config_manager.get_policy_config.return_value)
    mock_eng_cls.assert_called_once_with(
        mock_config_manager.get_warning_engine_config.return_value
    )
    mock_log_cls.assert_called_once_with(
        left_path=left_dir, transitions_only=True)
    mock_disp_cls.assert_called_once_with(
        window_name="VFCWS - Forward Collision Warning System"
    )
    assert mock_display.show_epipolar is False


def test_UT_MAIN_06_calibration_override_and_resolution_scaling(
    stereo_dirs: tuple[Path, Path],
    tmp_path: Path,
    mock_config_manager: MagicMock,
) -> None:
    """
    UT-MAIN-06 Expected Behaviors:
      - Calibration file values (fx, baseline, P2[0, 2]) override config defaults.
      - fx and cx scale proportionally when frame width differs from reference_width.
      - Falls back to YAML fx_native, cx_native, and baseline_m when calibration data is absent.
    """
    left_dir, right_dir = stereo_dirs
    calib_file = tmp_path / "calib.txt"
    calib_file.touch()

    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=str(calib_file),
        config="parameters_config.yaml",
    )

    # Frame width = 621 px (0.5x of reference_width = 1242.0 px)
    processed_frame = SimpleNamespace(
        is_valid=True,
        frame_id=1,
        timestamp=100.0,
        left_frame=np.zeros((188, 621, 3), dtype=np.uint8),
        right_frame=np.zeros((188, 621, 3), dtype=np.uint8),
    )

    mock_loader = MagicMock()
    mock_loader.get_next_frame.side_effect = [MagicMock(), None]

    # Case A: Calibration file provides fx=720.0, baseline=0.50, P2 cx=600.0
    p2_matrix = np.zeros((3, 4), dtype=np.float64)
    p2_matrix[0, 2] = 500.0
    mock_preproc_calib = MagicMock()
    mock_preproc_calib.fx = 700.0
    mock_preproc_calib.baseline = 0.50
    mock_preproc_calib.calib_data = {"P2": p2_matrix}
    mock_preproc_calib.process_pair.return_value = processed_frame

    mock_depth_inst = MagicMock()
    mock_depth_inst.process_frame.return_value = ({}, {})
    mock_filter_inst = MagicMock()
    mock_filter_inst.filter_vehicles.return_value = ([], None)
    mock_display = MagicMock(paused=False)
    mock_display.show.return_value = True

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc_calib),
        patch.object(app_main, "YOLOVehicleDetector"),
        patch.object(app_main, "ByteVehicleTracker"),
        patch.object(app_main, "StereoDepthEstimator", return_value=mock_depth_inst) as mock_depth_cls,
        patch.object(app_main, "InLaneRelevanceFilter", return_value=mock_filter_inst) as mock_filter_cls,
        patch.object(app_main, "KinematicsCalculator"),
        patch.object(app_main, "TtcDistanceWarningPolicy"),
        patch.object(app_main, "RuleBaseWarningEngine"),
        patch.object(app_main, "WarningEventLogger"),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
    ):
        app_main.main()

    mock_depth_cls.assert_called_once_with(
        fx=350.0,  # 700.0 * 0.5
        baseline=0.50,
        contact_patch_ratio=0.30,
        min_depth=1.5,
        max_depth=80.0,
    )
    mock_filter_cls.assert_called_once_with(
        fx=350.0,  # 700.0 * 0.5
        cx=250.0,  # 500.0 * 0.5
        lane_width=3.60,
        lateral_offset=0.0,
        min_depth=1.5,
        max_depth=80.0,
    )

    # Case B: No calibration file -> fallback to config values (fx=718.856, cx=607.1928, baseline=0.54)
    mock_args_no_calib = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=None,
        config="parameters_config.yaml",
    )
    mock_loader.get_next_frame.side_effect = [MagicMock(), None]
    mock_preproc_none = MagicMock(spec=["process_pair"])
    mock_preproc_none.process_pair.return_value = processed_frame

    with (
        patch.object(app_main, "parse_arguments",
                     return_value=mock_args_no_calib),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc_none),
        patch.object(app_main, "YOLOVehicleDetector"),
        patch.object(app_main, "ByteVehicleTracker"),
        patch.object(app_main, "StereoDepthEstimator", return_value=mock_depth_inst) as mock_depth_fallback,
        patch.object(app_main, "InLaneRelevanceFilter", return_value=mock_filter_inst) as mock_filter_fallback,
        patch.object(app_main, "KinematicsCalculator"),
        patch.object(app_main, "TtcDistanceWarningPolicy"),
        patch.object(app_main, "RuleBaseWarningEngine"),
        patch.object(app_main, "WarningEventLogger"),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
    ):
        app_main.main()

    assert mock_depth_fallback.call_args.kwargs["fx"] == pytest.approx(
        718.856 * 0.5)
    assert mock_depth_fallback.call_args.kwargs["baseline"] == 0.54
    assert mock_filter_fallback.call_args.kwargs["cx"] == pytest.approx(
        607.1928 * 0.5)


def test_UT_MAIN_07_single_frame_end_to_end_pipeline_orchestration(
    stereo_dirs: tuple[Path, Path], mock_config_manager: MagicMock
) -> None:
    """
    UT-MAIN-07 Expected Behaviors:
      - Executes full pipeline sequence across all subsystems on a valid frame.
      - Passes CIPV track ID into in_path_track_ids and logs WarningEvent with frame_id.
      - Flushes and closes logger and display upon stream completion.
    """
    left_dir, right_dir = stereo_dirs
    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=None,
        config="parameters_config.yaml",
    )

    left_img = np.zeros((375, 1242, 3), dtype=np.uint8)
    right_img = np.zeros((375, 1242, 3), dtype=np.uint8)
    processed_frame = SimpleNamespace(
        is_valid=True,
        frame_id=42,
        timestamp=1794335400.5,
        left_frame=left_img,
        right_frame=right_img,
    )

    mock_cipv = SimpleNamespace(track_id=7, z_m=18.0)
    mock_tracks = [SimpleNamespace(track_id=7)]
    mock_depths = {7: 18.0}
    mock_kinematics = SimpleNamespace(track_id=7, ttc=2.5)
    mock_risk = SimpleNamespace(risk_level="HIGH")
    mock_warning = SimpleNamespace(warning_level="CRITICAL", is_active=True)
    mock_view = np.zeros((501, 2484, 3), dtype=np.uint8)

    mock_loader = MagicMock()
    mock_loader.get_next_frame.side_effect = [MagicMock(), None]

    mock_preproc = MagicMock(spec=["process_pair"])
    mock_preproc.process_pair.return_value = processed_frame

    mock_det = MagicMock()
    mock_det.detect.return_value = ["det1"]

    mock_trk = MagicMock()
    mock_trk.update.return_value = mock_tracks

    mock_depth = MagicMock()
    mock_depth.process_frame.return_value = (mock_depths, {})

    mock_filter = MagicMock()
    mock_filter.filter_vehicles.return_value = ([mock_cipv], mock_cipv)

    mock_kin = MagicMock()
    mock_kin.compute_kinematics.return_value = mock_kinematics

    mock_policy = MagicMock()
    mock_policy.evaluate_risk.return_value = mock_risk

    mock_engine = MagicMock()
    mock_engine.process_risk_state.return_value = mock_warning

    mock_logger = MagicMock()
    mock_display = MagicMock(paused=False)
    mock_display.render.return_value = mock_view
    mock_display.show.return_value = True

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc),
        patch.object(app_main, "YOLOVehicleDetector", return_value=mock_det),
        patch.object(app_main, "ByteVehicleTracker", return_value=mock_trk),
        patch.object(app_main, "StereoDepthEstimator",
                     return_value=mock_depth),
        patch.object(app_main, "InLaneRelevanceFilter",
                     return_value=mock_filter),
        patch.object(app_main, "KinematicsCalculator", return_value=mock_kin),
        patch.object(app_main, "TtcDistanceWarningPolicy",
                     return_value=mock_policy),
        patch.object(app_main, "RuleBaseWarningEngine",
                     return_value=mock_engine),
        patch.object(app_main, "WarningEventLogger", return_value=mock_logger),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
    ):
        app_main.main()

    mock_det.detect.assert_called_once_with(left_img)
    mock_trk.update.assert_called_once_with(["det1"])
    mock_depth.process_frame.assert_called_once_with(
        tracks=mock_tracks, frame_left=left_img, frame_right=right_img
    )
    mock_filter.filter_vehicles.assert_called_once_with(
        tracks=mock_tracks, track_depths=mock_depths
    )
    mock_kin.update_trajectories.assert_called_once_with(
        spatial_states=[mock_cipv], timestamp=1794335400.5
    )
    mock_kin.compute_kinematics.assert_called_once_with(
        cipv=mock_cipv, timestamp=1794335400.5
    )
    mock_policy.evaluate_risk.assert_called_once_with(
        kinematics=mock_kinematics, timestamp=1794335400.5
    )
    mock_engine.process_risk_state.assert_called_once_with(
        risk_state=mock_risk, timestamp=1794335400.5
    )
    mock_logger.log_event.assert_called_once_with(
        event=mock_warning, frame_id=42)
    mock_display.render.assert_called_once_with(
        left_img=left_img,
        right_img=right_img,
        frame_id=42,
        timestamp=1794335400.5,
        tracks=mock_tracks,
        track_depths=mock_depths,
        in_path_track_ids={7},
        cipv=mock_cipv,
        cipv_kinematics=mock_kinematics,
        warning_event=mock_warning,
    )
    mock_display.show.assert_called_once_with(mock_view, delay_ms=100)
    mock_logger.close.assert_called_once()
    mock_display.close.assert_called_once()


def test_UT_MAIN_08_null_weights_graceful_fallback(
    stereo_dirs: tuple[Path, Path], mock_config_manager: MagicMock
) -> None:
    """
    UT-MAIN-08 Expected Behaviors:
      - Skips detector and tracker instantiation when detector.weights_path is None.
      - Renders clear-corridor frame with empty tracks/depths and None CIPV/warning.
    """
    left_dir, right_dir = stereo_dirs
    mock_config_manager.detector = {
        "weights_path": None, "conf_threshold": 0.10}

    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=None,
        config="parameters_config.yaml",
    )

    left_img = np.zeros((375, 1242, 3), dtype=np.uint8)
    right_img = np.zeros((375, 1242, 3), dtype=np.uint8)
    processed_frame = SimpleNamespace(
        is_valid=True,
        frame_id=1,
        timestamp=10.0,
        left_frame=left_img,
        right_frame=right_img,
    )

    mock_loader = MagicMock()
    mock_loader.get_next_frame.side_effect = [MagicMock(), None]
    mock_preproc = MagicMock(spec=["process_pair"])
    mock_preproc.process_pair.return_value = processed_frame
    mock_logger = MagicMock()
    mock_display = MagicMock(paused=False)
    mock_display.show.return_value = True

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc),
        patch.object(app_main, "YOLOVehicleDetector") as mock_det_cls,
        patch.object(app_main, "ByteVehicleTracker") as mock_trk_cls,
        patch.object(app_main, "StereoDepthEstimator"),
        patch.object(app_main, "InLaneRelevanceFilter"),
        patch.object(app_main, "KinematicsCalculator"),
        patch.object(app_main, "TtcDistanceWarningPolicy"),
        patch.object(app_main, "RuleBaseWarningEngine"),
        patch.object(app_main, "WarningEventLogger", return_value=mock_logger),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
    ):
        app_main.main()

    mock_det_cls.assert_not_called()
    mock_trk_cls.assert_not_called()
    mock_logger.log_event.assert_not_called()
    mock_display.render.assert_called_once_with(
        left_img=left_img,
        right_img=right_img,
        frame_id=1,
        timestamp=10.0,
        tracks=[],
        track_depths={},
        in_path_track_ids=set(),
        cipv=None,
        cipv_kinematics=None,
        warning_event=None,
    )
    mock_logger.close.assert_called_once()
    mock_display.close.assert_called_once()


def test_UT_MAIN_09_playback_pause_hold_and_user_exit(
    stereo_dirs: tuple[Path, Path], mock_config_manager: MagicMock
) -> None:
    """
    UT-MAIN-09 Expected Behaviors:
      - Does not fetch new frames from loader while display.paused is True.
      - Re-renders the last processed frame during pause.
      - Terminates main loop immediately when display.show() returns False and closes resources.
    """
    left_dir, right_dir = stereo_dirs
    mock_config_manager.detector = {
        "weights_path": None, "conf_threshold": 0.10}

    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=None,
        config="parameters_config.yaml",
    )

    processed_frame = SimpleNamespace(
        is_valid=True,
        frame_id=5,
        timestamp=50.0,
        left_frame=np.zeros((375, 1242, 3), dtype=np.uint8),
        right_frame=np.zeros((375, 1242, 3), dtype=np.uint8),
    )

    mock_loader = MagicMock()
    mock_loader.get_next_frame.return_value = MagicMock()
    mock_preproc = MagicMock(spec=["process_pair"])
    mock_preproc.process_pair.return_value = processed_frame

    mock_logger = MagicMock()
    mock_display = MagicMock()
    mock_display.paused = False

    def show_side_effect(view: Any, delay_ms: int) -> bool:
        if not mock_display.paused:
            mock_display.paused = True
            return True
        return False

    mock_display.show.side_effect = show_side_effect

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc),
        patch.object(app_main, "StereoDepthEstimator"),
        patch.object(app_main, "InLaneRelevanceFilter"),
        patch.object(app_main, "KinematicsCalculator"),
        patch.object(app_main, "TtcDistanceWarningPolicy"),
        patch.object(app_main, "RuleBaseWarningEngine"),
        patch.object(app_main, "WarningEventLogger", return_value=mock_logger),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
    ):
        app_main.main()

    assert mock_loader.get_next_frame.call_count == 1
    assert mock_display.render.call_count == 2
    assert mock_display.show.call_count == 2
    mock_logger.close.assert_called_once()
    mock_display.close.assert_called_once()


def test_UT_MAIN_10_finally_block_closes_resources_on_exception(
    stereo_dirs: tuple[Path, Path], mock_config_manager: MagicMock
) -> None:
    """
    UT-MAIN-10 Expected Behaviors:
      - Guarantees warning_logger.close() and display.close() execute via finally block
        even when an unexpected RuntimeError occurs mid-pipeline.
    """
    left_dir, right_dir = stereo_dirs
    mock_args = SimpleNamespace(
        left=str(left_dir),
        right=str(right_dir),
        calib=None,
        config="parameters_config.yaml",
    )

    processed_frame = SimpleNamespace(
        is_valid=True,
        frame_id=1,
        timestamp=1.0,
        left_frame=np.zeros((375, 1242, 3), dtype=np.uint8),
        right_frame=np.zeros((375, 1242, 3), dtype=np.uint8),
    )

    mock_loader = MagicMock()
    mock_loader.get_next_frame.return_value = MagicMock()
    mock_preproc = MagicMock(spec=["process_pair"])
    mock_preproc.process_pair.return_value = processed_frame

    mock_det = MagicMock()
    mock_det.detect.side_effect = RuntimeError("Simulated inference failure")

    mock_logger = MagicMock()
    mock_display = MagicMock(paused=False)

    with (
        patch.object(app_main, "parse_arguments", return_value=mock_args),
        patch.object(app_main, "ConfigManager",
                     return_value=mock_config_manager),
        patch.object(app_main, "StereoFrameLoader", return_value=mock_loader),
        patch.object(app_main, "StereoFramePreprocessor",
                     return_value=mock_preproc),
        patch.object(app_main, "YOLOVehicleDetector", return_value=mock_det),
        patch.object(app_main, "ByteVehicleTracker"),
        patch.object(app_main, "StereoDepthEstimator"),
        patch.object(app_main, "InLaneRelevanceFilter"),
        patch.object(app_main, "KinematicsCalculator"),
        patch.object(app_main, "TtcDistanceWarningPolicy"),
        patch.object(app_main, "RuleBaseWarningEngine"),
        patch.object(app_main, "WarningEventLogger", return_value=mock_logger),
        patch.object(app_main, "StereoDisplay", return_value=mock_display),
        pytest.raises(RuntimeError, match="Simulated inference failure"),
    ):
        app_main.main()

    mock_logger.close.assert_called_once()
    mock_display.close.assert_called_once()
