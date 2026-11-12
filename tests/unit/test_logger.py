"""
Unit Test Suite for VFCWS Warning Event Logger

"""

import csv
from pathlib import Path
import re
from typing import Dict, List

from src.core.dto import RiskLevel, WarningEvent, WarningLevel
from src.display.logger import WarningEventLogger


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    """Reads all rows from a generated CSV log file as dictionaries."""
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def make_event(
    timestamp: float = 1794335400.0,
    track_id: int | None = 3,
    warning_level: WarningLevel = WarningLevel.NONE,
    source_risk: RiskLevel = RiskLevel.NONE,
    distance_z_m: float | None = 45.0,
    ttc_seconds: float | None = 8.5,
    is_active: bool = False,
) -> WarningEvent:
    """Constructs a standardized WarningEvent DTO for test inputs."""
    return WarningEvent(
        timestamp=timestamp,
        track_id=track_id,
        warning_level=warning_level,
        source_risk=source_risk,
        distance_z_m=distance_z_m,
        ttc_seconds=ttc_seconds,
        is_active=is_active,
    )


# -----------------------------------------------------------------------------
# Unit Tests (UT-LOG-01 through UT-LOG-10)
# -----------------------------------------------------------------------------

def test_UT_LOG_01_extract_dataset_name_parsing() -> None:
    """
    UT-LOG-01 Expected Behaviors:
      - Skips generic folder tokens ('data', 'left', 'right', 'image_*').
      - Sanitizes special characters into underscores.
      - Falls back to 'dataset' when only skip tokens exist.
    """
    assert WarningEventLogger.extract_dataset_name(
        "data/sample_03/image_02/data") == "sample_03"
    assert WarningEventLogger.extract_dataset_name(
        "data/sample_03/image_02/data/") == "sample_03"
    assert WarningEventLogger.extract_dataset_name(
        "datasets/kitti@drive#05/image_left") == "kitti_drive_05"
    assert WarningEventLogger.extract_dataset_name(
        "data/image_02/data") == "dataset"


def test_UT_LOG_02_quiescent_frames_suppressed_without_file_creation(tmp_path: Path) -> None:
    """
    UT-LOG-02 Expected Behaviors:
      - Quiescent frames (WarningLevel.NONE -> WarningLevel.NONE) are suppressed even when track_id changes.
      - 'Warning Logs' directory and CSV file are not created if no warning ever activates.
    """
    logger = WarningEventLogger(base_dir=tmp_path, dataset_name="sample_03")

    quiescent_sequence = [
        (1, make_event(100.0, track_id=None,
         warning_level=WarningLevel.NONE, source_risk=RiskLevel.NONE)),
        (2, make_event(100.1, track_id=3,
         warning_level=WarningLevel.NONE, source_risk=RiskLevel.NONE)),
        (3, make_event(100.2, track_id=None,
         warning_level=WarningLevel.NONE, source_risk=RiskLevel.NONE)),
        (4, make_event(100.3, track_id=5,
         warning_level=WarningLevel.NONE, source_risk=RiskLevel.NONE)),
    ]

    for frame_id, event in quiescent_sequence:
        logger.log_event(event=event, frame_id=frame_id)

    logger.close()

    assert logger._log_file_path is None
    assert not (tmp_path / "Warning Logs").exists()


def test_UT_LOG_03_sequential_run_counter_and_filename_format(tmp_path: Path) -> None:
    """
    UT-LOG-03 Expected Behaviors:
      - Creates 'Warning Logs' directory upon first active warning.
      - Increments 4-digit run counter scoped to matching dataset name (run_0003).
      - Names file log_<dataset>_<run_XXXX>_<localhost_timestamp>.csv with expected headers.
    """
    log_dir = tmp_path / "Warning Logs"
    log_dir.mkdir(parents=True)

    # Pre-populate existing runs for sample_03 and an unrelated dataset
    (log_dir / "log_sample_03_run_0001_20261110_120000.csv").touch()
    (log_dir / "log_sample_03_run_0002_20261110_120500.csv").touch()
    (log_dir / "log_other_dataset_run_0009_20261110_120500.csv").touch()

    logger = WarningEventLogger(
        base_dir=tmp_path, left_path="data/sample_03/image_02/data")

    logger.log_event(
        make_event(1794335400.0, track_id=3, warning_level=WarningLevel.NONE,
                   source_risk=RiskLevel.LOW, is_active=False),
        frame_id=10,
    )
    logger.log_event(
        make_event(1794335400.1, track_id=3, warning_level=WarningLevel.CAUTION,
                   source_risk=RiskLevel.LOW, is_active=True),
        frame_id=11,
    )
    logger.close()

    assert logger._log_file_path is not None
    assert logger._log_file_path.exists()
    assert re.match(
        r"^log_sample_03_run_0003_\d{8}_\d{6}\.csv$", logger._log_file_path.name)

    with open(logger._log_file_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)

    assert headers == WarningEventLogger.CSV_HEADERS


def test_UT_LOG_04_fault_maturation_logs_pre_set_and_set_frames(tmp_path: Path) -> None:
    """
    UT-LOG-04 Expected Behaviors:
      - When a fault transitions from NONE to active warning, logs two rows:
        Row 1 records the preceding initiating frame with transition_type='PRE_SET'.
        Row 2 records the activation frame with transition_type='SET'.
    """
    logger = WarningEventLogger(base_dir=tmp_path, dataset_name="sample_03")

    # Frame 9: quiescent
    logger.log_event(
        make_event(1794335400.0, track_id=3, warning_level=WarningLevel.NONE,
                   source_risk=RiskLevel.NONE, is_active=False),
        frame_id=9,
    )
    # Frame 10: first risk frame (debounce frame 1)
    logger.log_event(
        make_event(1794335400.1, track_id=3, warning_level=WarningLevel.NONE,
                   source_risk=RiskLevel.LOW, distance_z_m=60.5, ttc_seconds=9.2, is_active=False),
        frame_id=10,
    )
    # Frame 11: fault matures and sets CAUTION (debounce frame 2)
    logger.log_event(
        make_event(1794335400.2, track_id=3, warning_level=WarningLevel.CAUTION,
                   source_risk=RiskLevel.LOW, distance_z_m=59.8, ttc_seconds=9.0, is_active=True),
        frame_id=11,
    )
    logger.close()

    rows = read_csv_rows(logger._log_file_path)
    assert len(rows) == 2

    assert rows[0]["frame_id"] == "10"
    assert rows[0]["warning_level"] == "NONE"
    assert rows[0]["source_risk"] == "LOW"
    assert rows[0]["is_active"] == "False"
    assert rows[0]["transition_type"] == "PRE_SET"

    assert rows[1]["frame_id"] == "11"
    assert rows[1]["warning_level"] == "CAUTION"
    assert rows[1]["source_risk"] == "LOW"
    assert rows[1]["is_active"] == "True"
    assert rows[1]["transition_type"] == "SET"


def test_UT_LOG_05_steady_continue_filtering_modes(tmp_path: Path) -> None:
    """
    UT-LOG-05 Expected Behaviors:
      - transitions_only=True suppresses steady CONTINUE frames.
      - transitions_only=False logs steady active frames with transition_type='CONTINUE'.
    """
    events = [
        (1, make_event(100.0, track_id=1, warning_level=WarningLevel.NONE,
         source_risk=RiskLevel.MEDIUM, is_active=False)),
        (2, make_event(100.1, track_id=1, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
        (3, make_event(100.2, track_id=1, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
        (4, make_event(100.3, track_id=1, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
    ]

    # Mode 1: transitions_only=True
    logger_filtered = WarningEventLogger(
        base_dir=tmp_path / "filtered", dataset_name="seq1", transitions_only=True)
    for fid, ev in events:
        logger_filtered.log_event(ev, frame_id=fid)
    logger_filtered.close()

    rows_filtered = read_csv_rows(logger_filtered._log_file_path)
    assert [r["transition_type"] for r in rows_filtered] == ["PRE_SET", "SET"]

    # Mode 2: transitions_only=False
    logger_all = WarningEventLogger(
        base_dir=tmp_path / "all", dataset_name="seq1", transitions_only=False)
    for fid, ev in events:
        logger_all.log_event(ev, frame_id=fid)
    logger_all.close()

    rows_all = read_csv_rows(logger_all._log_file_path)
    assert [r["transition_type"] for r in rows_all] == [
        "PRE_SET", "SET", "CONTINUE", "CONTINUE"]
    assert [r["frame_id"] for r in rows_all] == ["1", "2", "3", "4"]


def test_UT_LOG_06_latched_warning_recorded_under_transitions_only(tmp_path: Path) -> None:
    """
    UT-LOG-06 Expected Behaviors:
      - When warning level holds steady while raw sensor risk drops (RiskLevel.NONE)
        or track_id drops to None, logs transition_type='LATCHED' even with transitions_only=True.
    """
    logger = WarningEventLogger(
        base_dir=tmp_path, dataset_name="sample_03", transitions_only=True)

    sequence = [
        (10, make_event(100.0, track_id=3, warning_level=WarningLevel.NONE,
         source_risk=RiskLevel.MEDIUM, is_active=False)),
        (11, make_event(100.1, track_id=3, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
        # Risk drops to NONE while engine hold timer keeps WARNING active
        (12, make_event(100.2, track_id=3, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.NONE, is_active=True)),
        # Target momentarily lost (track_id=None) while WARNING remains latched
        (13, make_event(100.3, track_id=None, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.NONE, is_active=True)),
    ]

    for fid, ev in sequence:
        logger.log_event(ev, frame_id=fid)
    logger.close()

    rows = read_csv_rows(logger._log_file_path)
    assert [r["transition_type"]
            for r in rows] == ["PRE_SET", "SET", "LATCHED", "LATCHED"]
    assert [r["frame_id"] for r in rows] == ["10", "11", "12", "13"]


def test_UT_LOG_07_escalation_deescalation_and_clearance(tmp_path: Path) -> None:
    """
    UT-LOG-07 Expected Behaviors:
      - Records ESCALATED when warning severity increases.
      - Records DE_ESCALATED when warning severity steps down to a lower active level.
      - Records CLEARED when warning returns to WarningLevel.NONE.
    """
    logger = WarningEventLogger(
        base_dir=tmp_path, dataset_name="sample_03", transitions_only=True)

    sequence = [
        (10, make_event(100.0, track_id=3, warning_level=WarningLevel.NONE,
         source_risk=RiskLevel.LOW, is_active=False)),
        (11, make_event(100.1, track_id=3, warning_level=WarningLevel.CAUTION,
         source_risk=RiskLevel.LOW, is_active=True)),
        (12, make_event(100.2, track_id=3, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
        (13, make_event(100.3, track_id=3, warning_level=WarningLevel.CRITICAL,
         source_risk=RiskLevel.HIGH, is_active=True)),
        (14, make_event(100.4, track_id=3, warning_level=WarningLevel.CAUTION,
         source_risk=RiskLevel.LOW, is_active=True)),
        (15, make_event(100.5, track_id=3, warning_level=WarningLevel.NONE,
         source_risk=RiskLevel.NONE, is_active=False)),
    ]

    for fid, ev in sequence:
        logger.log_event(ev, frame_id=fid)
    logger.close()

    rows = read_csv_rows(logger._log_file_path)
    assert [r["transition_type"] for r in rows] == [
        "PRE_SET",
        "SET",
        "ESCALATED",
        "ESCALATED",
        "DE_ESCALATED",
        "CLEARED",
    ]
    assert [r["warning_level"] for r in rows] == [
        "NONE",
        "CAUTION",
        "WARNING",
        "CRITICAL",
        "CAUTION",
        "NONE",
    ]


def test_UT_LOG_08_active_target_vehicle_handover(tmp_path: Path) -> None:
    """
    UT-LOG-08 Expected Behaviors:
      - Logs transition_type='TARGET_HANDOVER' with the new track_id when an active
        warning transfers from one tracked vehicle to another.
    """
    logger = WarningEventLogger(
        base_dir=tmp_path, dataset_name="sample_03", transitions_only=True)

    sequence = [
        (19, make_event(100.0, track_id=3, warning_level=WarningLevel.NONE,
         source_risk=RiskLevel.MEDIUM, is_active=False)),
        (20, make_event(100.1, track_id=3, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
        (21, make_event(100.2, track_id=7, warning_level=WarningLevel.WARNING,
         source_risk=RiskLevel.MEDIUM, is_active=True)),
    ]

    for fid, ev in sequence:
        logger.log_event(ev, frame_id=fid)
    logger.close()

    rows = read_csv_rows(logger._log_file_path)
    assert len(rows) == 3
    assert rows[2]["frame_id"] == "21"
    assert rows[2]["track_id"] == "7"
    assert rows[2]["transition_type"] == "TARGET_HANDOVER"


def test_UT_LOG_09_telemetry_value_and_timestamp_formatting(tmp_path: Path) -> None:
    """
    UT-LOG-09 Expected Behaviors:
      - Unix epoch timestamps (> 1e6) format as UTC ISO-8601 strings.
      - Relative stream timestamps format as '+<seconds>.3fs'.
      - Distance and TTC format to 2 decimal places; None fields render as empty strings ''.
    """
    # 1. Epoch timestamp with valid numeric distance & TTC
    logger_epoch = WarningEventLogger(
        base_dir=tmp_path / "epoch", dataset_name="sample_03")
    logger_epoch.log_event(
        make_event(1794335400.5, track_id=4, warning_level=WarningLevel.CAUTION,
                   source_risk=RiskLevel.LOW, distance_z_m=24.567, ttc_seconds=5.432, is_active=True),
        frame_id=50,
    )
    logger_epoch.close()

    row_epoch = read_csv_rows(logger_epoch._log_file_path)[0]
    assert row_epoch["timestamp_epoch"] == "1794335400.500000"
    assert row_epoch["timestamp_iso"].endswith("+00:00")
    assert row_epoch["distance_z_m"] == "24.57"
    assert row_epoch["ttc_seconds"] == "5.43"

    # 2. Relative timestamp with None distance, TTC, and track_id
    logger_rel = WarningEventLogger(
        base_dir=tmp_path / "rel", dataset_name="sample_03")
    logger_rel.log_event(
        make_event(12.345, track_id=None, warning_level=WarningLevel.CRITICAL,
                   source_risk=RiskLevel.HIGH, distance_z_m=None, ttc_seconds=None, is_active=True),
        frame_id=51,
    )
    logger_rel.close()

    row_rel = read_csv_rows(logger_rel._log_file_path)[0]
    assert row_rel["timestamp_epoch"] == "12.345000"
    assert row_rel["timestamp_iso"] == "+12.345s"
    assert row_rel["track_id"] == ""
    assert row_rel["distance_z_m"] == ""
    assert row_rel["ttc_seconds"] == ""


def test_UT_LOG_10_idempotent_resource_closure(tmp_path: Path) -> None:
    """
    UT-LOG-10 Expected Behaviors:
      - close() flushes buffered rows, closes open file handles, and resets descriptors to None.
      - Calling close() multiple times or on an uninitialized logger does not raise exceptions.
    """
    # 1. Uninitialized logger close() safety
    uninit_logger = WarningEventLogger(
        base_dir=tmp_path / "uninit", dataset_name="sample_03")
    uninit_logger.close()
    assert uninit_logger._file_handle is None

    # 2. Active logger double close() idempotency
    active_logger = WarningEventLogger(
        base_dir=tmp_path / "active", dataset_name="sample_03")
    active_logger.log_event(
        make_event(1794335400.0, track_id=1, warning_level=WarningLevel.CRITICAL,
                   source_risk=RiskLevel.HIGH, is_active=True),
        frame_id=1,
    )
    log_path = active_logger._log_file_path
    assert log_path is not None

    active_logger.close()
    assert active_logger._file_handle is None
    assert active_logger._csv_writer is None

    # Second close call must be a clean no-op
    active_logger.close()

    rows = read_csv_rows(log_path)
    assert len(rows) == 1
    assert rows[0]["transition_type"] == "SET"
