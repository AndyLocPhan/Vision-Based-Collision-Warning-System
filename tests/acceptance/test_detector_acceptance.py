from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch

from src.core.dto import BoundingBox2D
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor
from src.perception.detector import IVehicleDetector, YOLOVehicleDetector

DATA_INGESTION_DIR = Path("tests/data/ingestion")
MODEL_WEIGHTS_PATH = Path("models/yolo_weights.pt")


# ==============================================================================
# Fixtures & Environment Setup
# ==============================================================================

@pytest.fixture
def dummy_weights_file(tmp_path: Path) -> str:
    """Creates a temporary weights file for isolated structural and defensive tests."""
    weights_file = tmp_path / "yolo_test_weights.pt"
    weights_file.write_bytes(b"dummy_weights_content")
    return str(weights_file)


@pytest.fixture
def sample_loader() -> StereoFrameLoader:
    """Initializes loader pointing to the test data."""
    left_dir = DATA_INGESTION_DIR / "image_02"
    right_dir = DATA_INGESTION_DIR / "image_03"
    if not left_dir.exists() or not right_dir.exists():
        pytest.skip(f"Test data not found in {DATA_INGESTION_DIR}")
    return StereoFrameLoader(left_source=str(left_dir), right_source=str(right_dir))


@pytest.fixture
def sample_preprocessor() -> StereoFramePreprocessor:
    """Initializes preprocessor using calibration file."""
    calib_file = DATA_INGESTION_DIR / "calib.txt"
    if not calib_file.exists():
        pytest.skip(f"calib.txt not found in {DATA_INGESTION_DIR}")
    return StereoFramePreprocessor(str(calib_file))


@pytest.fixture
def live_detector() -> YOLOVehicleDetector:
    """Instantiates detector using genuine weights"""
    return YOLOVehicleDetector(weights_path=str(MODEL_WEIGHTS_PATH), device="cpu")


def create_mock_detection_box(cls_id: int, conf: float, coords: list) -> MagicMock:
    """Builds a mock YOLO detection box with tensor properties."""
    box = MagicMock()
    box.cls = [torch.tensor(cls_id)]
    box.conf = [torch.tensor(conf)]
    box.xyxy = [torch.tensor(coords, dtype=torch.float32)]
    return box


# ==============================================================================
# UC-03 Acceptance Test Suite
# ==============================================================================

def test_at_det_01_nominal_forward_vehicle_detection(
    sample_loader: StereoFrameLoader,
    sample_preprocessor: StereoFramePreprocessor,
    live_detector: YOLOVehicleDetector,
):
    """
    AT-DET-01: Main Flow
    Executes detection on authentic preprocessed frame and validates detection payload.
    """
    assert isinstance(live_detector, IVehicleDetector)

    raw_pair = sample_loader.get_next_frame()
    assert raw_pair is not None

    preprocessed_pair = sample_preprocessor.process_pair(raw_pair)
    assert preprocessed_pair.left_frame.shape == (192, 640, 3)

    detections = live_detector.detect(preprocessed_pair.left_frame)

    assert isinstance(detections, list)
    target_classes = {"Car", "Van", "Truck"}

    for det in detections:
        assert isinstance(det, BoundingBox2D)
        assert det.class_name in target_classes
        assert det.class_id in YOLOVehicleDetector.TARGET_CLASSES
        assert det.confidence >= live_detector.conf_threshold

        x1, y1, x2, y2 = det.box
        assert 0 <= x1 < x2 <= 640
        assert 0 <= y1 < y2 <= 192
        assert det.width == (x2 - x1)
        assert det.height == (y2 - y1)


@patch("src.perception.detector.YOLO")
def test_at_det_02_target_class_filtering_and_suppression(
    mock_yolo_cls, dummy_weights_file: str
):
    """
    AT-DET-02: Main Flow
    Verifies that only Car, Van, and Truck are forwarded and other classes are dropped.
    """
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    # Mixed scene: Car (0), Pedestrian (3), Van (1), Cyclist (5), Truck (2)
    mock_boxes = [
        create_mock_detection_box(cls_id=0, conf=0.92, coords=[
                                  10.0, 20.0, 100.0, 120.0]),
        create_mock_detection_box(cls_id=3, conf=0.85, coords=[
                                  110.0, 25.0, 140.0, 90.0]),
        create_mock_detection_box(cls_id=1, conf=0.89, coords=[
                                  150.0, 30.0, 260.0, 140.0]),
        create_mock_detection_box(cls_id=5, conf=0.78, coords=[
                                  270.0, 40.0, 310.0, 80.0]),
        create_mock_detection_box(cls_id=2, conf=0.94, coords=[
                                  320.0, 10.0, 500.0, 180.0]),
    ]
    mock_result = MagicMock()
    mock_result.boxes = mock_boxes
    mock_model.predict.return_value = [mock_result]

    detector = YOLOVehicleDetector(
        weights_path=dummy_weights_file, device="cpu")
    input_frame = np.zeros((192, 640, 3), dtype=np.uint8)
    detections = detector.detect(input_frame)

    assert len(detections) == 3
    assert [d.class_name for d in detections] == ["Car", "Van", "Truck"]
    assert [d.class_id for d in detections] == [0, 1, 2]


@patch("src.perception.detector.YOLO")
def test_at_det_03_bounding_box_geometry_and_integer_casting(
    mock_yolo_cls, dummy_weights_file: str
):
    """
    AT-DET-03: Main Flow
    Validates integer pixel truncation and geometry derivation (width, height, center).
    """
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    # Sub-pixel floating coordinates
    mock_result = MagicMock()
    mock_result.boxes = [
        create_mock_detection_box(cls_id=0, conf=0.91, coords=[
                                  12.8, 34.2, 120.9, 85.7])
    ]
    mock_model.predict.return_value = [mock_result]

    detector = YOLOVehicleDetector(
        weights_path=dummy_weights_file, device="cpu")
    input_frame = np.zeros((192, 640, 3), dtype=np.uint8)
    detections = detector.detect(input_frame)

    assert len(detections) == 1
    det = detections[0]
    assert det.box == (12, 34, 120, 85)
    assert all(isinstance(coord, int) for coord in det.box)
    assert det.width == 108
    assert det.height == 51
    assert det.center == (66.0, 59.5)


def test_at_det_04_empty_scene_produces_clean_empty_detections(
    dummy_weights_file: str,
):
    """
    AT-DET-04: Alternative Flow.
    Verifies that empty results or scenes with zero vehicles yield [] without error.
    """
    with patch("src.perception.detector.YOLO") as mock_yolo_cls:
        mock_model = MagicMock()
        mock_yolo_cls.return_value = mock_model
        detector = YOLOVehicleDetector(
            weights_path=dummy_weights_file, device="cpu")

        input_frame = np.zeros((192, 640, 3), dtype=np.uint8)

        # Case A: Model returns empty predictions list
        mock_model.predict.return_value = []
        assert detector.detect(input_frame) == []

        # Case B: Model returns result object with boxes=None
        mock_res_none = MagicMock()
        mock_res_none.boxes = None
        mock_model.predict.return_value = [mock_res_none]
        assert detector.detect(input_frame) == []


def test_at_det_05_bad_frame_rejection(
    dummy_weights_file: str,
):
    """
    AT-DET-05: Alternative Flow
    Verifies that YOLOVehicleDetector rejects invalid frame payloads:
    """
    with patch("src.perception.detector.YOLO"):
        detector = YOLOVehicleDetector(
            weights_path=dummy_weights_file, device="cpu")

        invalid_payloads = [
            None,
            "raw_frame_path.png",
            ("invalid", "tuple"),
            [0] * 640,
            {"image": np.zeros((192, 640, 3), dtype=np.uint8)},
            np.zeros((375, 1242, 3), dtype=np.uint8),
            np.zeros((512, 1392, 3), dtype=np.uint8),
            np.zeros((192, 640), dtype=np.uint8),
            np.zeros((192, 640, 4), dtype=np.uint8),
            np.zeros((640, 192, 3), dtype=np.uint8),
        ]

        for bad_payload in invalid_payloads:
            with pytest.raises((TypeError, ValueError)):
                detector.detect(bad_payload)


def test_at_det_06_missing_model_weights_reporting():
    """
    AT-DET-07: Precondition.
    Verifies FileNotFoundError reporting when the weights path does not exist.
    """
    missing_path = "models/non_existent_weights.pt"
    with pytest.raises(FileNotFoundError, match=r"Model weights file not found"):
        YOLOVehicleDetector(weights_path=missing_path)


def test_at_det_07_sequential_stream_perception_handoff(
    sample_loader: StereoFrameLoader,
    sample_preprocessor: StereoFramePreprocessor,
    live_detector: YOLOVehicleDetector,
):
    """
    AT-DET-08: Postconditions.
    Traverses the dataset and validates continuous perception delivery.
    """
    frames_processed = 0

    while True:
        raw_pair = sample_loader.get_next_frame()
        if raw_pair is None:
            break

        preprocessed = sample_preprocessor.process_pair(raw_pair)
        detections = live_detector.detect(preprocessed.left_frame)

        # Validate that detection list is ready for tracking consumption
        assert isinstance(detections, list)
        for det in detections:
            assert isinstance(det, BoundingBox2D)
            assert det.class_name in {"Car", "Van", "Truck"}
            assert det.confidence >= live_detector.conf_threshold

        frames_processed += 1

    assert frames_processed == 5
