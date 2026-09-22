from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest
import torch

from src.core.dto import BoundingBox2D, StereoFramePair
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor
from src.perception.detector import YOLOVehicleDetector


# ==============================================================================
# Fixtures & Test Helpers
# ==============================================================================

@pytest.fixture
def dummy_weights(tmp_path: Path) -> str:
    """Creates a temporary weights file for detector initialization."""
    weight_file = tmp_path / "kitti_yolo_test.pt"
    weight_file.write_bytes(b"dummy_weights_content")
    return str(weight_file)


@pytest.fixture
def kitti_pipeline_env(tmp_path: Path):
    """Sets up a synthetic KITTI file tree with valid images, timestamps, and calib."""
    left_dir = tmp_path / "image_02"
    right_dir = tmp_path / "image_03"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    # Frame 0: Standard synthetic raw image (375 x 1242 x 3)
    frame_0 = np.full((375, 1242, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(left_dir / "000000.png"), frame_0)
    cv2.imwrite(str(right_dir / "000000.png"), frame_0)

    # Frame 1: Completely black image (375 x 1242 x 3)
    frame_1 = np.zeros((375, 1242, 3), dtype=np.uint8)
    cv2.imwrite(str(left_dir / "000001.png"), frame_1)
    cv2.imwrite(str(right_dir / "000001.png"), frame_1)

    # Timestamps (100 ms interval)
    ts_content = "2011-09-26 13:00:00.000000000\n2011-09-26 13:00:00.100000000\n"
    (left_dir / "timestamps.txt").write_text(ts_content)
    (right_dir / "timestamps.txt").write_text(ts_content)

    # Calibration file matching StereoFramePreprocessor requirements
    calib_file = tmp_path / "calib_cam_to_cam.txt"
    calib_content = (
        "S_rect_02: 1242.0 375.0\n"
        "K_02: 7.215377e+02 0.0 6.095593e+02 0.0 7.215377e+02 1.728540e+02 0.0 0.0 1.0\n"
        "D_02: 0.0 0.0 0.0 0.0 0.0\n"
        "R_rect_02: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n"
        "P_rect_02: 7.215377e+02 0.0 6.095593e+02 0.0 0.0 "
        "7.215377e+02 1.728540e+02 0.0 0.0 0.0 1.0 0.0\n"
        "K_03: 7.215377e+02 0.0 6.095593e+02 0.0 7.215377e+02 1.728540e+02 0.0 0.0 1.0\n"
        "D_03: 0.0 0.0 0.0 0.0 0.0\n"
        "R_rect_03: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0\n"
        "P_rect_03: 7.215377e+02 0.0 6.095593e+02 -3.875720e+02 0.0 "
        "7.215377e+02 1.728540e+02 0.0 0.0 0.0 1.0 0.0\n"
    )
    calib_file.write_text(calib_content)

    return {
        "left_dir": str(left_dir),
        "right_dir": str(right_dir),
        "calib_file": str(calib_file),
    }


def create_mock_box(cls_id: int, conf: float, coords: list[float]) -> MagicMock:
    """Helper creating a mock YOLO bounding box tensor structure."""
    box = MagicMock()
    box.cls = [torch.tensor(cls_id)]
    box.conf = [torch.tensor(conf)]
    box.xyxy = [torch.tensor(coords, dtype=torch.float32)]
    return box


# ==============================================================================
# Integration Tests: IT-PIPE-01 to IT-PIPE-14
# ==============================================================================

@patch("src.perception.detector.YOLO")
def test_it_pipe_01_nominal_pipeline_handoff(
    mock_yolo_cls, kitti_pipeline_env, dummy_weights
):
    """IT-PIPE-01: End-to-end stereo frame to detection handoff."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_result = MagicMock()
    mock_result.boxes = [
        create_mock_box(cls_id=0, conf=0.92, coords=[40.0, 30.0, 150.0, 110.0])
    ]
    mock_model.predict.return_value = [mock_result]

    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    raw_frame = loader.get_next_frame()
    assert isinstance(raw_frame, StereoFramePair)
    assert raw_frame.left_frame.shape == (375, 1242, 3)

    processed_frame = preprocessor.process_pair(raw_frame)
    assert isinstance(processed_frame, StereoFramePair)
    assert processed_frame.left_frame.shape == (192, 640, 3)

    detections = detector.detect(processed_frame.left_frame)
    assert len(detections) == 1
    assert detections[0].class_name == "Car"
    assert detections[0].box == (40, 30, 150, 110)
    assert isinstance(detections[0], BoundingBox2D)


def test_it_pipe_02_preprocessor_dimensional_contract(kitti_pipeline_env):
    """IT-PIPE-02: Preprocessor output shape and dtype compatibility."""
    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )

    raw_frame = loader.get_next_frame()
    processed = preprocessor.process_pair(raw_frame)

    assert isinstance(processed, StereoFramePair)
    assert processed.left_frame.shape == (192, 640, 3)
    assert processed.left_frame.dtype == np.uint8
    assert processed.right_frame.shape == (192, 640, 3)
    assert processed.right_frame.dtype == np.uint8


def test_it_pipe_03_stereo_pair_geometric_consistency(kitti_pipeline_env):
    """IT-PIPE-03: Synchronous left and right preprocessing geometry."""
    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )

    raw_frame = loader.get_next_frame()
    processed = preprocessor.process_pair(raw_frame)

    assert processed.left_frame.shape == processed.right_frame.shape
    assert processed.left_frame.ndim == 3


@patch("src.perception.detector.YOLO")
def test_it_pipe_04_detection_bounds_within_canvas(
    mock_yolo_cls, kitti_pipeline_env, dummy_weights
):
    """IT-PIPE-04: Detection coordinate scaling within preprocessed space."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_result = MagicMock()
    mock_result.boxes = [
        create_mock_box(cls_id=0, conf=0.88, coords=[0.0, 0.0, 120.0, 192.0]),
        create_mock_box(cls_id=1, conf=0.82, coords=[
                        200.0, 50.0, 640.0, 180.0]),
    ]
    mock_model.predict.return_value = [mock_result]

    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    raw_frame = loader.get_next_frame()
    processed = preprocessor.process_pair(raw_frame)
    detections = detector.detect(processed.left_frame)

    for det in detections:
        assert 0 <= det.x1 < det.x2 <= 640
        assert 0 <= det.y1 < det.y2 <= 192


def test_it_pipe_05_calibration_initialization_and_maps(kitti_pipeline_env):
    """IT-PIPE-05: Preprocessor correctly parses calibration and creates rectification maps."""
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )

    assert preprocessor.left_maps is not None
    assert preprocessor.right_maps is not None
    assert len(preprocessor.left_maps) == 2
    assert preprocessor.left_maps[0].shape == (375, 1242)


def test_it_pipe_06_missing_source_channel_raises_error(tmp_path):
    """IT-PIPE-06: StereoLoader halts when a channel directory is missing or empty."""
    left_dir = tmp_path / "valid_image_02"
    left_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(left_dir / "000000.png"),
                np.zeros((100, 100, 3), dtype=np.uint8))

    non_existent_right = tmp_path / "non_existent_image_03"

    with pytest.raises(NotADirectoryError):
        StereoFrameLoader(
            left_source=str(left_dir),
            right_source=str(non_existent_right),
        )


def test_it_pipe_07_corrupted_image_file_handling(tmp_path):
    """IT-PIPE-07: Corrupted or unreadable image files are safely handled without crash."""
    corrupt_left = tmp_path / "corrupt_left_dir"
    corrupt_right = tmp_path / "corrupt_right_dir"
    corrupt_left.mkdir(parents=True, exist_ok=True)
    corrupt_right.mkdir(parents=True, exist_ok=True)

    # Create zero-byte invalid image files
    (corrupt_left / "000000.png").touch()
    (corrupt_right / "000000.png").touch()

    loader = StereoFrameLoader(
        left_source=str(corrupt_left),
        right_source=str(corrupt_right),
    )
    frame = loader.get_next_frame()

    assert frame is None


@patch("src.perception.detector.YOLO")
def test_it_pipe_08_sequential_frame_state_isolation(
    mock_yolo_cls, kitti_pipeline_env, dummy_weights
):
    """IT-PIPE-08: Sequential frame execution without state retention."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    result_0 = MagicMock()
    result_0.boxes = [
        create_mock_box(cls_id=0, conf=0.90, coords=[10.0, 10.0, 100.0, 100.0])
    ]

    result_1 = MagicMock()
    result_1.boxes = []

    mock_model.predict.side_effect = [[result_0], [result_1]]

    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    # Frame 0 execution (contains target)
    frame_0 = loader.get_next_frame()
    detections_0 = detector.detect(
        preprocessor.process_pair(frame_0).left_frame
    )
    assert len(detections_0) == 1

    # Frame 1 execution (empty target scene)
    frame_1 = loader.get_next_frame()
    detections_1 = detector.detect(
        preprocessor.process_pair(frame_1).left_frame
    )
    assert len(detections_1) == 0


@patch("src.perception.detector.YOLO")
def test_it_pipe_09_variable_raw_dimension_adaptation(
    mock_yolo_cls, tmp_path, dummy_weights
):
    """IT-PIPE-09: Preprocessor adapts non-standard raw resolutions cleanly."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model
    mock_result = MagicMock()
    mock_result.boxes = []
    mock_model.predict.return_value = [mock_result]

    # Non-standard dimensions: 370 x 1224
    irregular_left = np.zeros((370, 1224, 3), dtype=np.uint8)
    irregular_right = np.zeros((370, 1224, 3), dtype=np.uint8)

    pair = StereoFramePair(
        frame_id=0,
        timestamp=0.0,
        left_frame=irregular_left,
        right_frame=irregular_right,
        is_valid=True,
    )

    preprocessor = StereoFramePreprocessor.__new__(StereoFramePreprocessor)
    preprocessor.left_maps = None
    preprocessor.right_maps = None

    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    processed = preprocessor.process_pair(pair)
    assert processed.left_frame.shape == (192, 640, 3)

    detections = detector.detect(processed.left_frame)
    assert isinstance(detections, list)


@patch("src.perception.detector.YOLO")
def test_it_pipe_10_zero_intensity_blank_frame_propagation(
    mock_yolo_cls, kitti_pipeline_env, dummy_weights
):
    """IT-PIPE-10: Zero-intensity / black frame pipeline propagation."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_result = MagicMock()
    mock_result.boxes = []
    mock_model.predict.return_value = [mock_result]

    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    _ = loader.get_next_frame()
    frame_1 = loader.get_next_frame()

    processed = preprocessor.process_pair(frame_1)
    assert np.all(processed.left_frame == 0)

    detections = detector.detect(processed.left_frame)
    assert detections == []


@patch("src.perception.detector.YOLO")
def test_it_pipe_11_dense_multi_vehicle_detection(
    mock_yolo_cls, kitti_pipeline_env, dummy_weights
):
    """IT-PIPE-11: Concurrent multi-class vehicle perception."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_boxes = [
        create_mock_box(cls_id=0, conf=0.92, coords=[
                        20.0, 40.0, 120.0, 110.0]),
        create_mock_box(cls_id=0, conf=0.88, coords=[
                        140.0, 50.0, 230.0, 120.0]),
        create_mock_box(cls_id=1, conf=0.85, coords=[
                        250.0, 30.0, 380.0, 150.0]),
        create_mock_box(cls_id=2, conf=0.91, coords=[
                        400.0, 10.0, 580.0, 180.0]),
    ]
    mock_result = MagicMock()
    mock_result.boxes = mock_boxes
    mock_model.predict.return_value = [mock_result]

    loader = StereoFrameLoader(
        left_source=kitti_pipeline_env["left_dir"],
        right_source=kitti_pipeline_env["right_dir"],
    )
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    raw_frame = loader.get_next_frame()
    processed = preprocessor.process_pair(raw_frame)
    detections = detector.detect(processed.left_frame)

    assert len(detections) == 4
    assert [d.class_name for d in detections] == ["Car", "Car", "Van", "Truck"]
    assert all(isinstance(d, BoundingBox2D) for d in detections)


def test_it_pipe_12_preprocessor_rejects_corrupted_stereopair(kitti_pipeline_env):
    """IT-PIPE-12: Malformed / corrupted stereo pair input rejection."""
    preprocessor = StereoFramePreprocessor(
        calib_file_path=kitti_pipeline_env["calib_file"]
    )

    corrupted_payloads = [
        None,
        ("invalid", "tuple"),
        np.zeros((192, 640, 3)),
    ]

    for payload in corrupted_payloads:
        with pytest.raises((TypeError, AttributeError)):
            preprocessor.process_pair(payload)


@patch("src.perception.detector.YOLO")
def test_it_pipe_13_detector_enforces_expected_input_dimensions(
    mock_yolo_cls, dummy_weights
):
    """IT-PIPE-13: Dimension mismatch rejection in detector."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    # Mismatched input shape: 375 x 1242 instead of expected 192 x 640
    mismatched_frame = np.zeros((375, 1242, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match=r"Input frame dimension mismatch"):
        detector.detect(mismatched_frame)


def test_it_pipe_14_stereo_temporal_desynchronization_and_repair(tmp_path):
    """IT-PIPE-14: Stereo timestamp desynchronization rejection and repair."""
    left_dir = tmp_path / "strict_left"
    right_dir = tmp_path / "strict_right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)

    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(left_dir / "000000.png"), dummy_img)
    cv2.imwrite(str(right_dir / "000000.png"), dummy_img)

    # 50 ms difference exceeds default 30 ms sync_tolerance
    (left_dir / "timestamps.txt").write_text("2011-09-26 13:00:00.000000000\n")
    (right_dir / "timestamps.txt").write_text("2011-09-26 13:00:00.050000000\n")

    loader_strict = StereoFrameLoader(
        left_source=str(left_dir),
        right_source=str(right_dir),
        sync_tolerance_sec=0.030,
    )
    assert len(loader_strict) == 0

    # Verification of timestamp repair when companion channel lacks timestamp file
    (right_dir / "timestamps.txt").unlink()
    loader_repaired = StereoFrameLoader(
        left_source=str(left_dir),
        right_source=str(right_dir),
    )
    assert len(loader_repaired) == 1
    repaired_pair = loader_repaired.get_next_frame()
    assert repaired_pair is not None
    assert repaired_pair.is_valid is True
