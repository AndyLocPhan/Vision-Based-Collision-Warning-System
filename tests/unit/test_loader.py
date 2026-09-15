from pathlib import Path
import cv2
import numpy as np
import pytest

from src.core.dto import StereoFramePair
from src.ingestion.loader import StereoFrameLoader


def create_synthetic_image(path: Path, width: int = 120, height: int = 60) -> None:
    """Creates a synthetic BGR image file for test fixtures."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


@pytest.fixture
def kitti_dataset_fixture(tmp_path: Path):
    """Creates a mock KITTI raw sequence with 3 synchronized pairs."""
    left_parent = tmp_path / "image_02"
    right_parent = tmp_path / "image_03"
    left_data = left_parent / "data"
    right_data = right_parent / "data"

    left_data.mkdir(parents=True)
    right_data.mkdir(parents=True)

    timestamps = [
        "2011-09-26 13:00:00.000000000\n",
        "2011-09-26 13:00:00.103300000\n",
        "2011-09-26 13:00:00.206600000\n",
    ]
    with open(left_parent / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(timestamps)
    with open(right_parent / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(timestamps)

    for i in range(3):
        create_synthetic_image(left_data / f"{i:06d}.png")
        create_synthetic_image(right_data / f"{i:06d}.png")

    return left_parent, right_parent


# ============================================================================
# 1. Normal Ingestion & Flow Control Tests
# ============================================================================

def test_ut_load_01_sequential_loading_and_exhaustion(kitti_dataset_fixture):
    left_src, right_src = kitti_dataset_fixture
    loader = StereoFrameLoader(str(left_src), str(right_src), fps=10.0)

    assert len(loader) == 3

    pair_0 = loader.get_next_frame()
    assert isinstance(pair_0, StereoFramePair)
    assert pair_0.frame_id == 0
    assert pair_0.left_frame.shape == (60, 120, 3)
    assert pair_0.right_frame.shape == (60, 120, 3)

    pair_1 = loader.get_next_frame()
    assert pair_1.frame_id == 1
    assert pytest.approx(pair_1.timestamp -
                         pair_0.timestamp, abs=1e-4) == 0.1033

    pair_2 = loader.get_next_frame()
    assert pair_2.frame_id == 2

    # Exhaustion
    assert loader.get_next_frame() is None
    assert loader.get_next_frame() is None


def test_ut_load_02_reset_rewinds_stream(kitti_dataset_fixture):
    left_src, right_src = kitti_dataset_fixture
    loader = StereoFrameLoader(str(left_src), str(right_src))

    _ = loader.get_next_frame()
    _ = loader.get_next_frame()
    assert loader.current_pair_idx == 2

    loader.reset()
    assert loader.current_pair_idx == 0

    rewound_pair = loader.get_next_frame()
    assert rewound_pair is not None
    assert rewound_pair.frame_id == 0


def test_ut_load_03_direct_nested_directory_resolution(kitti_dataset_fixture):
    left_parent, right_parent = kitti_dataset_fixture

    loader = StereoFrameLoader(
        left_source=str(left_parent / "data"),
        right_source=str(right_parent / "data"),
    )
    assert len(loader) == 3
    pair = loader.get_next_frame()
    assert pair is not None
    assert pair.frame_id == 0


# ============================================================================
# 2. Timestamp Fallback & Imputation Tests
# ============================================================================

def test_ut_load_04_companion_mirroring_single_missing_file(kitti_dataset_fixture):
    left_parent, right_parent = kitti_dataset_fixture

    # Remove the entire right camera timestamps file
    right_ts_file = right_parent / "timestamps.txt"
    if right_ts_file.exists():
        right_ts_file.unlink()

    loader = StereoFrameLoader(str(left_parent), str(right_parent), fps=10.0)

    # Must mirror all 3 frames without any drops from clock drift
    assert len(loader) == 3
    p0 = loader.get_next_frame()
    p1 = loader.get_next_frame()
    p2 = loader.get_next_frame()

    assert p0 is not None and p1 is not None and p2 is not None
    assert pytest.approx(p1.timestamp - p0.timestamp, abs=1e-4) == 0.1033


def test_ut_load_05_companion_empirical_rate_uneven_count(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    # Left has 3 frames with empirical dt = 0.105s
    for i in range(3):
        create_synthetic_image(left_dir / f"{i:03d}.png")
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines([
            "2011-09-26 13:00:00.000000000\n",
            "2011-09-26 13:00:00.105000000\n",
            "2011-09-26 13:00:00.210000000\n",
        ])

    # Right has 4 images and NO timestamps.txt
    for i in range(4):
        create_synthetic_image(right_dir / f"{i:03d}.png")

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)

    # Right channel synthesizes 4 frames using Left's empirical dt (0.105s).
    # Left has 3 frames, Right has 4 frames -> 3 synchronized pairs matched.
    assert len(loader) == 3
    p0 = loader.get_next_frame()
    p1 = loader.get_next_frame()
    p2 = loader.get_next_frame()

    assert p0 is not None and p1 is not None and p2 is not None


def test_ut_load_06_both_channels_missing_timestamps(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    for i in range(3):
        create_synthetic_image(left_dir / f"{i}.png")
        create_synthetic_image(right_dir / f"{i}.png")

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)
    assert len(loader) == 3

    p0 = loader.get_next_frame()
    p1 = loader.get_next_frame()
    assert pytest.approx(p0.timestamp, abs=1e-4) == 0.0
    assert pytest.approx(p1.timestamp, abs=1e-4) == 0.10


def test_ut_load_07_internal_gap_interpolation(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    # 3 images per channel
    for i in range(3):
        create_synthetic_image(left_dir / f"{i:02d}.png")
        create_synthetic_image(right_dir / f"{i:02d}.png")

    # Right has all 3 timestamps
    with open(right_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines([
            "2011-09-26 13:00:00.000000000\n",
            "2011-09-26 13:00:00.100000000\n",
            "2011-09-26 13:00:00.200000000\n",
        ])

    # Left is missing frame 1 timestamp (gap of 0.200s between entry 0 and entry 1)
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines([
            "2011-09-26 13:00:00.000000000\n",
            "2011-09-26 13:00:00.200000000\n",
        ])

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)
    assert len(loader) == 3

    p0 = loader.get_next_frame()
    p1 = loader.get_next_frame()
    p2 = loader.get_next_frame()

    assert p2 is not None
    assert pytest.approx(p1.timestamp - p0.timestamp, abs=1e-4) == 0.100
    assert pytest.approx(p2.timestamp - p1.timestamp, abs=1e-4) == 0.100


def test_ut_load_08_trailing_timestamp_extrapolation(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    for i in range(3):
        create_synthetic_image(left_dir / f"{i}.png")
        create_synthetic_image(right_dir / f"{i}.png")

    # Only 2 timestamps provided for 3 frames
    ts_data = [
        "2011-09-26 13:00:00.000000000\n",
        "2011-09-26 13:00:00.100000000\n",
    ]
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(ts_data)
    with open(right_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(ts_data)

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)
    assert len(loader) == 3

    loader.get_next_frame()
    p1 = loader.get_next_frame()
    p2 = loader.get_next_frame()

    assert pytest.approx(p2.timestamp - p1.timestamp, abs=1e-4) == 0.100


def test_ut_load_09_excess_timestamp_truncation(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    # 2 images, but 4 timestamp rows
    for i in range(2):
        create_synthetic_image(left_dir / f"{i}.png")
        create_synthetic_image(right_dir / f"{i}.png")

    ts_data = [
        "2011-09-26 13:00:00.000000000\n",
        "2011-09-26 13:00:00.100000000\n",
        "2011-09-26 13:00:00.200000000\n",
        "2011-09-26 13:00:00.300000000\n",
    ]
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(ts_data)
    with open(right_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines(ts_data)

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)
    assert len(loader) == 2


def test_ut_load_10_malformed_timestamp_rows(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    for i in range(2):
        create_synthetic_image(left_dir / f"{i}.png")
        create_synthetic_image(right_dir / f"{i}.png")

    # Garbage rows interspersed with valid rows
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.write("CORRUPTED_HEADER_DATA\n")
        f.write("2011-09-26 13:00:00.000000000\n")
        f.write("UNPARSEABLE_STRING_ROW\n")
        f.write("2011-09-26 13:00:00.100000000\n")

    loader = StereoFrameLoader(str(left_dir), str(right_dir), fps=10.0)
    assert len(loader) == 2


# ============================================================================
# 3. Fault Tolerance & Corner Cases Tests
# ============================================================================

def test_ut_load_11_asymmetric_dropped_frames(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    # Left: 3 frames (0.00, 0.10, 0.20)
    create_synthetic_image(left_dir / "00.png")
    create_synthetic_image(left_dir / "01.png")
    create_synthetic_image(left_dir / "02.png")
    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines([
            "2011-09-26 13:00:00.000000000\n",
            "2011-09-26 13:00:00.100000000\n",
            "2011-09-26 13:00:00.200000000\n",
        ])

    # Right: Frame 1 dropped (images: 00 and 02)
    create_synthetic_image(right_dir / "00.png")
    create_synthetic_image(right_dir / "02.png")
    with open(right_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.writelines([
            "2011-09-26 13:00:00.005000000\n",
            "2011-09-26 13:00:00.202000000\n",
        ])

    loader = StereoFrameLoader(str(left_dir), str(
        right_dir), sync_tolerance_sec=0.030)
    assert len(loader) == 2

    p0 = loader.get_next_frame()
    p1 = loader.get_next_frame()

    assert pytest.approx(p1.timestamp - p0.timestamp, abs=1e-3) == 0.200


def test_ut_load_12_clock_drift_exceeds_tolerance(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    create_synthetic_image(left_dir / "00.png")
    create_synthetic_image(right_dir / "00.png")

    with open(left_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.write("2011-09-26 13:00:00.000000000\n")
    with open(right_dir / "timestamps.txt", "w", encoding="utf-8") as f:
        f.write("2011-09-26 13:00:05.000000000\n")  # 5.0s offset (> 0.030s)

    loader = StereoFrameLoader(str(left_dir), str(
        right_dir), sync_tolerance_sec=0.030)
    assert len(loader) == 0
    assert loader.get_next_frame() is None


def test_ut_load_13_invalid_directory_path(tmp_path: Path):
    non_existent = tmp_path / "missing_dir"
    valid_dir = tmp_path / "valid_dir"
    valid_dir.mkdir()

    with pytest.raises(NotADirectoryError):
        StereoFrameLoader(str(non_existent), str(valid_dir))


def test_ut_load_14_empty_directory_raises_file_not_found(tmp_path: Path):
    empty_left = tmp_path / "empty_left"
    empty_right = tmp_path / "empty_right"
    empty_left.mkdir()
    empty_right.mkdir()

    with pytest.raises(FileNotFoundError):
        StereoFrameLoader(str(empty_left), str(empty_right))


def test_ut_load_15_corrupted_image_handling(tmp_path: Path):
    left_dir = tmp_path / "left"
    right_dir = tmp_path / "right"
    left_dir.mkdir()
    right_dir.mkdir()

    (left_dir / "00.png").write_bytes(b"CORRUPTED_BINARY_HEADER")
    (right_dir / "00.png").write_bytes(b"CORRUPTED_BINARY_HEADER")

    loader = StereoFrameLoader(str(left_dir), str(right_dir))
    assert len(loader) == 1
    assert loader.get_next_frame() is None
