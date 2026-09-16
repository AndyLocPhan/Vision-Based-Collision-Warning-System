from pathlib import Path
import numpy as np
import pytest

from src.core.dto import StereoFramePair
from src.ingestion.preprocessor import StereoFramePreprocessor


def create_synthetic_calib_file(filepath: Path, omit_key: str = "") -> Path:
    """Generates a valid mock KITTI calib.txt file."""
    lines = [
        "calib_time: 09-Jan-2012 13:57:47",
        "corner_dist: 9.950000e-02",
        "S_rect_02: 1242.0 375.0",
        "K_02: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0",
        "D_02: 0.0 0.0 0.0 0.0 0.0",
        "R_rect_02: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0",
        "P_rect_02: 1.0 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0",
        "S_rect_03: 1242.0 375.0",
        "K_03: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0",
        "D_03: 0.0 0.0 0.0 0.0 0.0",
        "R_rect_03: 1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0",
        "P_rect_03: 1.0 0.0 0.0 -0.5 0.0 1.0 0.0 0.0 0.0 0.0 1.0 0.0",
    ]
    if omit_key:
        lines = [line for line in lines if not line.startswith(omit_key)]

    filepath.write_text("\n".join(lines), encoding="utf-8")
    return filepath


def create_dummy_pair(h: int = 375, w: int = 1242) -> StereoFramePair:
    """Creates a synthetic raw stereo pair for image processing tests."""
    left = np.full((h, w, 3), 120, dtype=np.uint8)
    right = np.full((h, w, 3), 140, dtype=np.uint8)
    return StereoFramePair(
        frame_id=42,
        timestamp=1317042000.123,
        left_frame=left,
        right_frame=right,
        is_valid=True,
    )


def test_ut_pre_01_parse_valid_calib_with_metadata(tmp_path: Path):
    """UT-PRE-01: Verify parser extracts numeric matrices and skips string metadata."""
    calib_file = create_synthetic_calib_file(tmp_path / "calib.txt")
    preprocessor = StereoFramePreprocessor(str(calib_file))

    parsed = preprocessor._parse_kitti_calib(calib_file)
    assert "calib_time" not in parsed
    assert "P_rect_02" in parsed
    assert parsed["P_rect_02"].shape == (12,)
    assert parsed["K_02"].shape == (9,)
    assert parsed["D_02"].shape == (5,)


def test_ut_pre_02_calib_file_not_found(tmp_path: Path):
    """UT-PRE-02: Ensure FileNotFoundError is raised when calib path does not exist."""
    missing_file = tmp_path / "non_existent_calib.txt"
    with pytest.raises(FileNotFoundError):
        StereoFramePreprocessor(str(missing_file))


def test_ut_pre_03_calib_missing_required_keys(tmp_path: Path):
    """UT-PRE-03: Ensure ValueError is raised if essential matrices are absent."""
    incomplete_file = create_synthetic_calib_file(
        tmp_path / "calib_missing.txt", omit_key="P_rect_02"
    )
    with pytest.raises(ValueError) as exc_info:
        StereoFramePreprocessor(str(incomplete_file))
    assert "Missing essential projection" in str(exc_info.value)


def test_ut_pre_04_invalid_or_empty_calib_path():
    """UT-PRE-04: Ensure None or empty calibration paths raise ValueError."""
    with pytest.raises(ValueError):
        StereoFramePreprocessor(calib_file_path=None)

    with pytest.raises(ValueError):
        StereoFramePreprocessor(calib_file_path="")


def test_ut_pre_05_strict_output_resolution(tmp_path: Path):
    """UT-PRE-05: Ensure output resolution strictly adheres to TARGET_SIZE (640, 192)."""
    calib_file = create_synthetic_calib_file(tmp_path / "calib.txt")
    preprocessor = StereoFramePreprocessor(str(calib_file))

    arbitrary_pair = create_dummy_pair(h=500, w=800)
    processed = preprocessor.process_pair(arbitrary_pair)

    target_w, target_h = StereoFramePreprocessor.TARGET_SIZE
    assert processed.left_frame.shape == (target_h, target_w, 3)
    assert processed.right_frame.shape == (target_h, target_w, 3)


def test_ut_pre_06_dto_metadata_preservation(tmp_path: Path):
    """UT-PRE-06: Verify frame_id, timestamp, and validity flags survive preprocessing."""
    calib_file = create_synthetic_calib_file(tmp_path / "calib.txt")
    preprocessor = StereoFramePreprocessor(str(calib_file))

    original = create_dummy_pair()
    processed = preprocessor.process_pair(original)

    assert processed.frame_id == original.frame_id
    assert processed.timestamp == original.timestamp
    assert processed.is_valid == original.is_valid


def test_ut_pre_07_rectification_transform_execution(tmp_path: Path):
    """UT-PRE-07: Verify undistort/rectify maps execute remap without crashing."""
    calib_file = create_synthetic_calib_file(tmp_path / "calib.txt")
    preprocessor = StereoFramePreprocessor(str(calib_file))

    assert preprocessor.left_maps is not None
    assert preprocessor.right_maps is not None

    left_in = np.zeros((375, 1242, 3), dtype=np.uint8)
    right_in = np.zeros((375, 1242, 3), dtype=np.uint8)

    rect_l, rect_r = preprocessor.rectify(left_in, right_in)
    assert rect_l.shape == (375, 1242, 3)
    assert rect_r.shape == (375, 1242, 3)
