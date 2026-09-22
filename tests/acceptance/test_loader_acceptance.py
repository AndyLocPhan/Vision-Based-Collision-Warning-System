from pathlib import Path
import shutil
import cv2
import numpy as np
import pytest

from src.core.dto import StereoFramePair
from src.ingestion.loader import StereoFrameLoader

DATA_INGESTION_DIR = Path("tests/data/ingestion")


# ==============================================================================
# Test Fixtures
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
def missing_one_timestamp_file(test_data_folder: Path) -> Path:
    """Mutates baseline to remove timestamps.txt from the right camera channel."""
    ts_file = test_data_folder / "image_03" / "timestamps.txt"
    if ts_file.exists():
        ts_file.unlink()
    return test_data_folder


@pytest.fixture
def missing_both_timestamps_files(test_data_folder: Path) -> Path:
    """Mutates baseline to remove timestamps.txt from both camera channels."""
    left_ts = test_data_folder / "image_02" / "timestamps.txt"
    right_ts = test_data_folder / "image_03" / "timestamps.txt"
    if left_ts.exists():
        left_ts.unlink()
    if right_ts.exists():
        right_ts.unlink()
    return test_data_folder


@pytest.fixture
def dropped_timestamp_line_slice(test_data_folder: Path) -> Path:
    """Mutates baseline by dropping timestamp index 2 from right camera (creating gap)."""
    ts_file = test_data_folder / "image_03" / "timestamps.txt"
    lines = ts_file.read_text(encoding="utf-8").splitlines()
    lines.pop(2)
    ts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return test_data_folder


@pytest.fixture
def intermediate_dropped_frame_slice(test_data_folder: Path) -> Path:
    """Mutates baseline by deleting frame 2 from the right camera image folder."""
    img_dir = test_data_folder / "image_03"
    if (img_dir / "data").is_dir():
        img_dir = img_dir / "data"

    valid_exts = {".png", ".jpg", ".jpeg"}
    images = sorted([p for p in img_dir.iterdir()
                    if p.suffix.lower() in valid_exts])

    # Delete the middle image (index 2) without modifying timestamps.txt
    images[2].unlink()

    return test_data_folder


@pytest.fixture
def leading_dropped_frame_slice(test_data_folder: Path) -> Path:
    """Mutates baseline by deleting leading frame 000000.png and timestamp from left camera."""
    candidates = [
        test_data_folder / "image_02" / "data" / "000000.png",
        test_data_folder / "image_02" / "000000.png",
    ]
    for frame_file in candidates:
        if frame_file.exists():
            frame_file.unlink()

    # Drop leading timestamp line
    ts_file = test_data_folder / "image_02" / "timestamps.txt"
    if ts_file.exists():
        lines = ts_file.read_text(encoding="utf-8").splitlines()
        if lines:
            lines.pop(0)
            ts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return test_data_folder


@pytest.fixture
def clock_jitter_slice(test_data_folder: Path) -> Path:
    """Introduces 45 ms timestamp jitter to right camera frame 0 (> 30 ms tolerance)."""
    ts_file = test_data_folder / "image_03" / "timestamps.txt"
    lines = ts_file.read_text(encoding="utf-8").splitlines()
    lines[0] = "2011-09-26 13:00:00.045000000"
    ts_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return test_data_folder


# ==============================================================================
# UC-01 Acceptance Test Suite
# ==============================================================================

def test_at_load_01_nominal_dual_stream_ingestion(test_data_folder: Path):
    """AT-LOAD-01: Main flow nominal verification using real data."""
    loader = StereoFrameLoader(
        left_source=str(test_data_folder / "image_02"),
        right_source=str(test_data_folder / "image_03"),
        fps=10.0,
        sync_tolerance_sec=0.030,
    )

    assert len(loader) == 5
    first_pair = loader.get_next_frame()
    assert first_pair is not None
    assert isinstance(first_pair, StereoFramePair)
    assert first_pair.is_valid is True

    # Validate image buffer presence, 3-channel structure, and content texture
    assert isinstance(first_pair.left_frame, np.ndarray)
    assert first_pair.left_frame.ndim == 3
    assert first_pair.left_frame.shape[2] == 3
    assert first_pair.left_frame.dtype == np.uint8

    second_pair = loader.get_next_frame()
    assert second_pair is not None
    delta_t = second_pair.timestamp - first_pair.timestamp
    assert 0.08 <= delta_t <= 0.12, f"Unexpected inter-frame interval: {delta_t:.4f}s"


def test_at_load_02_inaccessible_source_reporting(tmp_path: Path):
    """AT-LOAD-02: Alternative flow error handling for missing filesystem paths."""
    valid_left = tmp_path / "valid_image_02" / "data"
    valid_left.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(valid_left / "000000.png"),
                np.zeros((10, 10, 3), dtype=np.uint8))

    non_existent_right = tmp_path / "non_existent_image_03"

    with pytest.raises(NotADirectoryError, match=r"Directory not found"):
        StereoFrameLoader(
            left_source=str(valid_left.parent),
            right_source=str(non_existent_right),
        )


def test_at_load_03_empty_channel_error_reporting(tmp_path: Path):
    """AT-LOAD-03: Alternative flow error handling when a directory contains no images."""
    empty_left_data = tmp_path / "empty_image_02" / "data"
    valid_right_data = tmp_path / "valid_image_03" / "data"
    empty_left_data.mkdir(parents=True, exist_ok=True)
    valid_right_data.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(valid_right_data / "000000.png"),
        np.zeros((10, 10, 3), dtype=np.uint8),
    )

    with pytest.raises(FileNotFoundError, match=r"No valid image files found"):
        StereoFrameLoader(
            left_source=str(empty_left_data.parent),
            right_source=str(valid_right_data.parent),
        )


def test_at_load_04_missing_companion_timestamp_file_mirroring(
    missing_one_timestamp_file: Path,
):
    """AT-LOAD-04: Channel clock mirroring when one camera lacks timestamps.txt."""
    loader = StereoFrameLoader(
        left_source=str(missing_one_timestamp_file / "image_02"),
        right_source=str(missing_one_timestamp_file / "image_03"),
    )

    # Loader mirrors companion timestamps when frame counts match
    assert len(loader) == 5
    pair = loader.get_next_frame()
    assert pair is not None
    assert pair.timestamp > 0.0


def test_at_load_05_missing_both_timestamp_files_nominal_synthesis(
    missing_both_timestamps_files: Path,
):
    """AT-LOAD-05: Timestamp synthesis when neither channel has timestamps.txt."""
    loader = StereoFrameLoader(
        left_source=str(missing_both_timestamps_files / "image_02"),
        right_source=str(missing_both_timestamps_files / "image_03"),
        fps=10.0,
    )

    assert len(loader) == 5
    pair_0 = loader.get_next_frame()
    pair_1 = loader.get_next_frame()
    assert pair_0 is not None and pair_1 is not None
    assert np.isclose(pair_0.timestamp, 0.0)
    assert np.isclose(pair_1.timestamp, 0.1)


def test_at_load_06_intermittent_dropped_timestamp_gap_imputation(
    dropped_timestamp_line_slice: Path,
):
    """AT-LOAD-06: Gap interpolation and cross-referencing on dropped timestamp lines."""
    loader = StereoFrameLoader(
        left_source=str(dropped_timestamp_line_slice / "image_02"),
        right_source=str(dropped_timestamp_line_slice / "image_03"),
    )

    # Internal gap on right channel should be imputed using left companion clock
    assert len(loader) == 5
    frames = [loader.get_next_frame() for _ in range(5)]
    assert all(f is not None for f in frames)
    for idx in range(4):
        delta = frames[idx + 1].timestamp - frames[idx].timestamp
        assert 0.08 <= delta <= 0.12


def test_at_load_07_asymmetric_intermediate_dropped_frame_rejection(
    intermediate_dropped_frame_slice: Path,
):
    """AT-LOAD-07: Stereo matcher omits unmatched frame when one side drops an image."""
    loader = StereoFrameLoader(
        left_source=str(intermediate_dropped_frame_slice / "image_02"),
        right_source=str(intermediate_dropped_frame_slice / "image_03"),
        sync_tolerance_sec=0.030,
    )

    # 5 left frames vs 4 right frames (frame 02 missing) -> 4 synchronized pairs
    assert len(loader) == 4
    pairs = [loader.get_next_frame() for _ in range(4)]
    assert all(p is not None for p in pairs)
    assert [p.frame_id for p in pairs] == [0, 1, 2, 3]


def test_at_load_08_asymmetric_boundary_frame_alignment(
    leading_dropped_frame_slice: Path,
):
    """AT-LOAD-08: Stream matcher synchronizes subsequent frames if lead frame is missing."""
    loader = StereoFrameLoader(
        left_source=str(leading_dropped_frame_slice / "image_02"),
        right_source=str(leading_dropped_frame_slice / "image_03"),
        sync_tolerance_sec=0.030,
    )

    # Left missing 000000 -> right 000000 skipped, pairs form starting from 000001
    assert len(loader) == 4
    first_matched = loader.get_next_frame()
    assert first_matched is not None
    assert first_matched.frame_id == 0


def test_at_load_09_clock_jitter_exceeding_tolerance_rejection(
    clock_jitter_slice: Path,
):
    """AT-LOAD-09: Rejection of frame pairs where timing jitter exceeds SLA tolerance."""
    loader = StereoFrameLoader(
        left_source=str(clock_jitter_slice / "image_02"),
        right_source=str(clock_jitter_slice / "image_03"),
        sync_tolerance_sec=0.030,
    )

    # Frame 0 had 45 ms skew (> 30 ms threshold); only 4 pairs should synchronize
    assert len(loader) == 4


def test_at_load_10_postcondition_stream_exhaustion_and_reset(
    test_data_folder: Path,
):
    """AT-LOAD-10: Stream exhaustion signaling and reset capability for replay."""
    loader = StereoFrameLoader(
        left_source=str(test_data_folder / "image_02"),
        right_source=str(test_data_folder / "image_03"),
    )

    for _ in range(5):
        assert loader.get_next_frame() is not None

    # End of stream must return None
    assert loader.get_next_frame() is None

    # Reset restores stream to beginning
    loader.reset()
    replayed_first = loader.get_next_frame()
    assert replayed_first is not None
    assert replayed_first.frame_id == 0
