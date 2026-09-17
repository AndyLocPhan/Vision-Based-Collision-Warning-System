from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch

from src.core.dto import BoundingBox2D
from src.perception.detector import IVehicleDetector, YOLOVehicleDetector


@pytest.fixture
def dummy_weights(tmp_path: Path) -> str:
    """Creates a temporary dummy weights file on disk."""
    weight_file = tmp_path / "kitti_yolo_test.pt"
    weight_file.write_bytes(b"dummy_weights_content")
    return str(weight_file)


@pytest.fixture
def dummy_frame() -> np.ndarray:
    """Generates a dummy 192x640x3 RGB frame matching rectified stereo input."""
    return np.zeros((192, 640, 3), dtype=np.uint8)


def create_mock_box(cls_id: int, conf: float, coords: list[float]) -> MagicMock:
    """Creates a mock YOLO box object with tensor attributes."""
    box = MagicMock()
    box.cls = [torch.tensor(cls_id)]
    box.conf = [torch.tensor(conf)]
    box.xyxy = [torch.tensor(coords, dtype=torch.float32)]
    return box


# -----------------------------------------------------------------------------
# UT-DET-01 to UT-DET-04: Initialization & Hardware Selection
# -----------------------------------------------------------------------------

def test_UT_DET_01_missing_weights_raises_filenotfound():
    """UT-DET-01: Verifies FileNotFoundError when weights path does not exist."""
    with pytest.raises(FileNotFoundError, match="Model weights file not found"):
        YOLOVehicleDetector(weights_path="/non/existent/path/weights.pt")


@patch("src.perception.detector.YOLO")
@patch("torch.cuda.is_available", return_value=True)
def test_UT_DET_02_device_auto_selects_cuda_when_available(mock_cuda, mock_yolo, dummy_weights):
    """UT-DET-02: Device 'auto' sets cuda:0 if CUDA is present."""
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="auto")
    assert detector.device == "cuda:0"
    mock_yolo.return_value.to.assert_called_once_with("cuda:0")


@patch("src.perception.detector.YOLO")
@patch("torch.cuda.is_available", return_value=False)
def test_UT_DET_03_device_auto_selects_cpu_on_macos(mock_cuda, mock_yolo, dummy_weights):
    """UT-DET-03: Device 'auto' defaults safely to cpu."""
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="auto")
    assert detector.device == "cpu"
    mock_yolo.return_value.to.assert_called_once_with("cpu")


@patch("src.perception.detector.YOLO")
@patch("torch.cuda.is_available", return_value=True)
def test_UT_DET_04_explicit_device_override(mock_cuda, mock_yolo, dummy_weights):
    """UT-DET-04: Explicitly specified device overrides auto detection."""
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")
    assert detector.device == "cpu"
    mock_yolo.return_value.to.assert_called_once_with("cpu")


# -----------------------------------------------------------------------------
# UT-DET-05 to UT-DET-08: Inference Parsing, Filtering & Truncation
# -----------------------------------------------------------------------------

@patch("src.perception.detector.YOLO")
def test_UT_DET_05_detect_parses_target_classes(mock_yolo_cls, dummy_weights, dummy_frame):
    """UT-DET-05: Verifies successful extraction of Car, Van, and Truck."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_boxes = [
        create_mock_box(cls_id=0, conf=0.95, coords=[
                        10.0, 20.0, 100.0, 120.0]),
        create_mock_box(cls_id=1, conf=0.88, coords=[
                        150.0, 30.0, 260.0, 140.0]),
        create_mock_box(cls_id=2, conf=0.91, coords=[
                        300.0, 10.0, 480.0, 180.0]),
    ]
    mock_result = MagicMock()
    mock_result.boxes = mock_boxes
    mock_model.predict.return_value = [mock_result]

    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")
    assert isinstance(detector, IVehicleDetector)

    detections = detector.detect(dummy_frame)

    assert len(detections) == 3

    # Car validation
    assert detections[0].class_id == 0
    assert detections[0].class_name == "Car"
    assert pytest.approx(detections[0].confidence, 0.01) == 0.95
    assert detections[0].box == (10, 20, 100, 120)
    assert detections[0].width == 90
    assert detections[0].height == 100
    assert detections[0].center == (55.0, 70.0)

    # Van validation
    assert detections[1].class_id == 1
    assert detections[1].class_name == "Van"
    assert pytest.approx(detections[1].confidence, 0.01) == 0.88
    assert detections[1].box == (150, 30, 260, 140)

    # Truck validation
    assert detections[2].class_id == 2
    assert detections[2].class_name == "Truck"
    assert pytest.approx(detections[2].confidence, 0.01) == 0.91
    assert detections[2].box == (300, 10, 480, 180)


@patch("src.perception.detector.YOLO")
def test_UT_DET_06_detect_preserves_all_vehicles_and_filters_non_vehicles(
    mock_yolo_cls, dummy_weights, dummy_frame
):
    """UT-DET-06: Verifies Car, Van, and Truck are kept while non-vehicles are dropped."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_boxes = [
        create_mock_box(cls_id=0, conf=0.92, coords=[
                        10.0, 20.0, 100.0, 120.0]),  # Car
        create_mock_box(cls_id=3, conf=0.85, coords=[
                        110.0, 25.0, 140.0, 90.0]),   # Pedestrian
        create_mock_box(cls_id=1, conf=0.89, coords=[
                        150.0, 30.0, 260.0, 140.0]),  # Van
        create_mock_box(cls_id=5, conf=0.78, coords=[
                        270.0, 40.0, 310.0, 80.0]),   # Other
        create_mock_box(cls_id=2, conf=0.94, coords=[
                        320.0, 10.0, 500.0, 180.0]),  # Truck
    ]
    mock_result = MagicMock()
    mock_result.boxes = mock_boxes
    mock_model.predict.return_value = [mock_result]

    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")
    detections = detector.detect(dummy_frame)

    assert len(detections) == 3
    assert [d.class_name for d in detections] == ["Car", "Van", "Truck"]
    assert [d.class_id for d in detections] == [0, 1, 2]


@patch("src.perception.detector.YOLO")
def test_UT_DET_07_detect_handles_empty_predictions(mock_yolo_cls, dummy_weights, dummy_frame):
    """UT-DET-07: Verifies clean handling when no objects or empty results are returned."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model
    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")

    mock_model.predict.return_value = []
    assert detector.detect(dummy_frame) == []

    mock_result_none = MagicMock()
    mock_result_none.boxes = None
    mock_model.predict.return_value = [mock_result_none]
    assert detector.detect(dummy_frame) == []

    mock_result_empty = MagicMock()
    mock_result_empty.boxes = []
    mock_model.predict.return_value = [mock_result_empty]
    assert detector.detect(dummy_frame) == []


@patch("src.perception.detector.YOLO")
def test_UT_DET_08_detect_casts_floating_coordinates_to_integers(
    mock_yolo_cls, dummy_weights, dummy_frame
):
    """UT-DET-08: Validates float-to-int coordinate truncation for pixel indexing."""
    mock_model = MagicMock()
    mock_yolo_cls.return_value = mock_model

    mock_result = MagicMock()
    mock_result.boxes = [
        create_mock_box(cls_id=0, conf=0.90, coords=[12.8, 34.2, 120.9, 85.7])
    ]
    mock_model.predict.return_value = [mock_result]

    detector = YOLOVehicleDetector(weights_path=dummy_weights, device="cpu")
    detections = detector.detect(dummy_frame)

    assert len(detections) == 1
    assert detections[0].box == (12, 34, 120, 85)
    assert all(isinstance(coord, int) for coord in detections[0].box)


# -----------------------------------------------------------------------------
# UT-DET-09 & UT-DET-10: Architecture Contract & Parameter Enforcement
# -----------------------------------------------------------------------------

def test_UT_DET_09_abstract_interface_enforcement():
    """UT-DET-09: Asserts IVehicleDetector cannot be instantiated without detect()."""
    class IncompleteDetector(IVehicleDetector):
        pass

    with pytest.raises(TypeError, match="Can't instantiate abstract class"):
        IncompleteDetector()


def test_UT_DET_10_vehicle_detector_invalid_parameters(dummy_frame):
    """UT-DET-10: Asserts detect() raises TypeError when passed wrong parameters."""
    class DummyDetector(IVehicleDetector):
        def detect(self, frame: np.ndarray) -> list[BoundingBox2D]:
            return []

    detector = DummyDetector()

    with pytest.raises(TypeError):
        detector.detect()

    with pytest.raises(TypeError):
        detector.detect(image=dummy_frame)

    with pytest.raises(TypeError):
        detector.detect(dummy_frame, extra_param=True)
