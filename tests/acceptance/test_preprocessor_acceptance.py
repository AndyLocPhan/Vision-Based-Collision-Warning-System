from pathlib import Path
import shutil
import numpy as np
import pytest

from src.core.dto import StereoFramePair
from src.ingestion.loader import StereoFrameLoader
from src.ingestion.preprocessor import StereoFramePreprocessor

DATA_INGESTION_DIR = Path("tests/data/ingestion")


# ==============================================================================
# Fixtures & Environment Setup
# ==============================================================================

@pytest.fixture
def test_data_folder(tmp_path: Path) -> Path:
    """main test data folder"""
    if not DATA_INGESTION_DIR.exists():
        pytest.skip(
            f"Test data not found at {DATA_INGESTION_DIR.resolve()}"
        )
    target_dir = tmp_path / "ingestion"
    shutil.copytree(DATA_INGESTION_DIR, target_dir)
    return target_dir


@pytest.fixture
def preprocessor_instance(test_data_folder: Path) -> StereoFramePreprocessor:
    """Instantiates StereoFramePreprocessor with real calibration data."""
    calib_file = test_data_folder / "calib.txt"
    return StereoFramePreprocessor(str(calib_file))


@pytest.fixture
def loader_instance(test_data_folder: Path) -> StereoFrameLoader:
    """Instantiates StereoFrameLoader pointing to real stereo video data."""
    return StereoFrameLoader(
        left_source=str(test_data_folder / "image_02"),
        right_source=str(test_data_folder / "image_03"),
        fps=10.0,
        sync_tolerance_sec=0.030,
    )


# ==============================================================================
# UC-02 Acceptance Test Suite
# ==============================================================================

def test_at_pre_01_nominal_stream_preprocessing(
    loader_instance: StereoFrameLoader,
    preprocessor_instance: StereoFramePreprocessor,
):
    """
    AT-PRE-01: Main Flow
    Processes continuous stereo stream and verifies output dimensional contracts:
      - Epipolar rectification matches calibration canvas dimensions.
      - Final preprocessed arrays equal (192, 640, 3) for YOLO detection.
    """
    processed_count = 0
    target_w, target_h = StereoFramePreprocessor.TARGET_SIZE
    assert (target_w, target_h) == (640, 192)

    assert preprocessor_instance.left_maps is not None
    assert preprocessor_instance.right_maps is not None
    assert len(preprocessor_instance.left_maps) == 2
    assert len(preprocessor_instance.right_maps) == 2
    map_h, map_w = preprocessor_instance.left_maps[0].shape

    while True:
        raw_pair = loader_instance.get_next_frame()
        if raw_pair is None:
            break

        rect_l, rect_r = preprocessor_instance.rectify(
            raw_pair.left_frame, raw_pair.right_frame
        )
        assert rect_l.shape == (map_h, map_w, 3)
        assert rect_r.shape == (map_h, map_w, 3)
        assert rect_l.dtype == np.uint8
        assert rect_r.dtype == np.uint8

        processed_pair = preprocessor_instance.process_pair(raw_pair)

        assert isinstance(processed_pair, StereoFramePair)
        assert processed_pair.left_frame.shape == (192, 640, 3)
        assert processed_pair.right_frame.shape == (192, 640, 3)
        assert processed_pair.left_frame.shape == (target_h, target_w, 3)
        assert processed_pair.right_frame.shape == (target_h, target_w, 3)
        assert processed_pair.left_frame.dtype == np.uint8
        assert processed_pair.right_frame.dtype == np.uint8
        assert processed_pair.is_valid is True

        processed_count += 1

    assert processed_count == 5


def test_at_pre_02_missing_or_invalid_calibration_path(tmp_path: Path):
    """
    AT-PRE-02: Alternative Flow.
    Missing or invalid calibration paths raise appropriate exceptions.
    """
    non_existent = tmp_path / "non_existent_calib.txt"

    with pytest.raises(FileNotFoundError):
        StereoFramePreprocessor(str(non_existent))

    with pytest.raises(ValueError, match=r"calib_file_path must be provided"):
        StereoFramePreprocessor(calib_file_path="")

    with pytest.raises(ValueError, match=r"calib_file_path must be provided"):
        StereoFramePreprocessor(calib_file_path=None)


def test_at_pre_03_malformed_calibration_matrix_rejection(
    test_data_folder: Path,
):
    """
    AT-PRE-03: Alternative Flow.
    Validates rejection when essential calibration matrices are missing.
    """
    calib_file = test_data_folder / "calib.txt"
    lines = calib_file.read_text(encoding="utf-8").splitlines()

    # Omit essential projection matrix P_rect_02
    corrupted_lines = [
        line for line in lines if not line.startswith("P_rect_02")]
    calib_file.write_text("\n".join(corrupted_lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Missing essential projection"):
        StereoFramePreprocessor(str(calib_file))


def test_at_pre_04_metadata_fidelity_across_stream(
    loader_instance: StereoFrameLoader,
    preprocessor_instance: StereoFramePreprocessor,
):
    """
    AT-PRE-05: Postcondition.
    Verifies metadata preservation across all processed frames.
    """
    prev_timestamp = -1.0

    for expected_id in range(5):
        raw_pair = loader_instance.get_next_frame()
        assert raw_pair is not None

        processed = preprocessor_instance.process_pair(raw_pair)

        # Verify strict metadata continuity
        assert processed.frame_id == expected_id
        assert processed.frame_id == raw_pair.frame_id
        assert processed.timestamp == raw_pair.timestamp
        assert processed.is_valid == raw_pair.is_valid
        assert processed.timestamp > prev_timestamp

        prev_timestamp = processed.timestamp


def test_at_pre_05_corrupted_payload_rejection(
    preprocessor_instance: StereoFramePreprocessor,
):
    """
    AT-PRE-06: Alternative Flow.
    Verifies rejection of non-StereoFramePair inputs.
    """
    invalid_payloads = [
        None,
        ("invalid", "tuple"),
        np.zeros((192, 640, 3), dtype=np.uint8),
        "string_payload",
    ]

    for payload in invalid_payloads:
        with pytest.raises(TypeError, match=r"Expected StereoFramePair instance"):
            preprocessor_instance.process_pair(payload)


def test_at_pre_06_stream_exhaustion_termination(
    loader_instance: StereoFrameLoader,
    preprocessor_instance: StereoFramePreprocessor,
):
    """
    AT-PRE-07: Alternative Flow.
    Verifies session termination when the input stream reaches EOF.
    """
    while loader_instance.get_next_frame() is not None:
        pass

    # End-of-stream yields None
    eof_frame = loader_instance.get_next_frame()
    assert eof_frame is None

    # Processing loop safely terminates without invoking process_pair on None
    terminated = False
    if eof_frame is None:
        terminated = True

    assert terminated is True
