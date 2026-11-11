"""
Warning Event Logger Module for recording warning events.

Recorded logs are stored Warning Logs folder
File Naming Convention:
    log_<video_dataset_name>_<run_XXXX>_<localhost_timestamp>.csv
    Example: log_sample_03_run_0001_20261111_001530.csv
"""

from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Optional, Union

from src.core.dto import RiskLevel, WarningEvent, WarningLevel


@dataclass
class BufferedFrame:
    """Snapshot of a single frame's warning event and frame index."""
    frame_id: Optional[int]
    event: WarningEvent


class WarningEventLogger:
    """
    Manages structured event logging for the Forward Collision Warning system.

    """

    CSV_HEADERS = [
        "timestamp_epoch",
        "timestamp_iso",
        "frame_id",
        "track_id",
        "warning_level",
        "source_risk",
        "distance_z_m",
        "ttc_seconds",
        "is_active",
        "transition_type",
    ]

    LEVEL_WEIGHTS = {
        WarningLevel.NONE: 0,
        WarningLevel.CAUTION: 1,
        WarningLevel.WARNING: 2,
        WarningLevel.CRITICAL: 3,
    }

    RISK_WEIGHTS = {
        RiskLevel.NONE: 0,
        RiskLevel.LOW: 1,
        RiskLevel.MEDIUM: 2,
        RiskLevel.HIGH: 3,
    }

    def __init__(
        self,
        base_dir: Optional[Union[str, Path]] = None,
        dataset_name: Optional[Union[str, Path]] = None,
        left_path: Optional[Union[str, Path]] = None,
        transitions_only: bool = True,
    ) -> None:

        if base_dir is None:
            self.base_dir = Path(__file__).resolve().parent.parent.parent
        else:
            self.base_dir = Path(base_dir).resolve()

        self.log_dir = self.base_dir / "Warning Logs"
        self.localhost_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        raw_source = dataset_name or left_path or "dataset"
        self.dataset_name = self.extract_dataset_name(raw_source)
        self.transitions_only = transitions_only

        # 2-frame history buffer [prev_frame, curr_frame]
        self._frame_buffer: deque[BufferedFrame] = deque(maxlen=2)

        # File I/O descriptors
        self._file_handle: Optional[open] = None
        self._csv_writer: Optional[csv.DictWriter] = None
        self._log_file_path: Optional[Path] = None

    @staticmethod
    def extract_dataset_name(path_input: Union[str, Path]) -> str:
        """
        Extracts the dataset identifier from an input directory path

        """
        parts = [p for p in Path(
            path_input).parts if p and p not in (".", "/", "\\")]
        skip_tokens = {"data", "left", "right", "image_left", "image_right"}

        for part in reversed(parts):
            clean = part.strip("/\\")
            clean_lower = clean.lower()
            if clean_lower in skip_tokens or clean_lower.startswith("image"):
                continue
            return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in clean).strip("_")

        return "dataset"

    def _get_next_run_number(self) -> int:
        """
        Scans existing log files matching 'log_<dataset>_run_<XXXX>_*.csv'
        in 'Warning Logs' and returns the next sequential run integer.
        """
        if not self.log_dir.exists():
            return 1

        pattern = re.compile(
            rf"^log_{re.escape(self.dataset_name)}_run_(\d+)_.*\.csv$"
        )

        existing_runs = []
        for file_path in self.log_dir.glob("*.csv"):
            match = pattern.match(file_path.name)
            if match:
                existing_runs.append(int(match.group(1)))

        return max(existing_runs) + 1 if existing_runs else 1

    def _ensure_log_file(self) -> Path:
        """
        Initializes the 'Warning Logs' folder and opens the target CSV file upon
        the first true warning event.
        """
        if self._file_handle is not None and self._log_file_path is not None:
            return self._log_file_path

        self.log_dir.mkdir(parents=True, exist_ok=True)

        # 4-digit run identifier: run_0001, run_0002, ...
        run_number = self._get_next_run_number()
        run_tag = f"run_{run_number:04d}"

        # Naming convention: log_<video_dataset_name>_<run_XXXX>_<localhost_timestamp>.csv
        filename = f"log_{self.dataset_name}_{run_tag}_{self.localhost_timestamp}.csv"
        self._log_file_path = self.log_dir / filename

        self._file_handle = open(
            self._log_file_path, mode="a", newline="", encoding="utf-8"
        )
        self._csv_writer = csv.DictWriter(
            self._file_handle, fieldnames=self.CSV_HEADERS)
        self._csv_writer.writeheader()
        self._file_handle.flush()

        print(
            f"[INFO] Initialized Warning Event Log: {self._log_file_path.name}")
        return self._log_file_path

    def _classify_lifecycle_event(
        self,
        prev_buffered: Optional[BufferedFrame],
        curr_buffered: BufferedFrame,
    ) -> Optional[str]:
        """
        Evaluates 2 consecutive frames to classify warning lifecycle transitions.
        Suppresses nominal driving frames where no warning exists.
        """
        curr_event = curr_buffered.event
        curr_level = curr_event.warning_level

        if prev_buffered is None:
            if curr_level != WarningLevel.NONE and curr_event.is_active:
                return "SET"
            return None

        prev_event = prev_buffered.event
        prev_level = prev_event.warning_level

        # 1. Quiescent nominal corridor: no warning before and no warning now
        if prev_level == WarningLevel.NONE and curr_level == WarningLevel.NONE:
            return None

        # 2. Fault maturation: risk persisted across consecutive frames, warning is now SET
        if prev_level == WarningLevel.NONE and curr_level != WarningLevel.NONE:
            return "SET"

        # 3. Fault cleared: warning returned to normal
        if prev_level != WarningLevel.NONE and curr_level == WarningLevel.NONE:
            return "CLEARED"

        # 4. Target vehicle handover while alert remains active
        if (
            curr_event.track_id != prev_event.track_id
            and curr_event.track_id is not None
            and prev_event.track_id is not None
        ):
            return "TARGET_HANDOVER"

        # 5. Escalation / De-escalation
        curr_weight = self.LEVEL_WEIGHTS.get(curr_level, 0)
        prev_weight = self.LEVEL_WEIGHTS.get(prev_level, 0)

        if curr_weight > prev_weight:
            return "ESCALATED"
        if curr_weight < prev_weight:
            return "DE_ESCALATED"

        # 6. Steady tier: distinguish between active CONTINUE and engine LATCHED hold
        curr_risk_weight = self.RISK_WEIGHTS.get(curr_event.source_risk, 0)
        is_risk_dropped = (
            curr_event.source_risk == RiskLevel.NONE
            or curr_risk_weight < curr_weight
            or curr_event.track_id is None
        )

        if is_risk_dropped:
            transition = "LATCHED"
        else:
            transition = "CONTINUE"

        if self.transitions_only and transition == "CONTINUE":
            return None

        return transition

    def _write_row(self, buffered: BufferedFrame, transition_type: str) -> None:
        """Writes a standardized event entry to the CSV file."""
        self._ensure_log_file()
        event = buffered.event
        frame_id = buffered.frame_id

        iso_str = (
            datetime.fromtimestamp(
                event.timestamp, tz=timezone.utc).isoformat()
            if event.timestamp > 1e6
            else f"+{event.timestamp:.3f}s"
        )

        row_data = {
            "timestamp_epoch": f"{event.timestamp:.6f}",
            "timestamp_iso": iso_str,
            "frame_id": frame_id if frame_id is not None else "",
            "track_id": event.track_id if event.track_id is not None else "",
            "warning_level": event.warning_level.name,
            "source_risk": event.source_risk.name if isinstance(event.source_risk, RiskLevel) else "",
            "distance_z_m": f"{event.distance_z_m:.2f}" if event.distance_z_m is not None else "",
            "ttc_seconds": f"{event.ttc_seconds:.2f}" if event.ttc_seconds is not None else "",
            "is_active": event.is_active,
            "transition_type": transition_type,
        }

        self._csv_writer.writerow(row_data)
        self._file_handle.flush()

    def log_event(
        self,
        event: WarningEvent,
        frame_id: Optional[int] = None,
    ) -> None:

        curr_buffered = BufferedFrame(frame_id=frame_id, event=event)
        prev_buffered = self._frame_buffer[-1] if len(
            self._frame_buffer) > 0 else None

        transition = self._classify_lifecycle_event(
            prev_buffered, curr_buffered)

        # Update consecutive frame buffer
        self._frame_buffer.append(curr_buffered)

        if transition is None:
            return

        # When a fault is set, log the previous frame (pre-activation threat) followed by the set frame
        if transition == "SET":
            if prev_buffered is not None:
                self._write_row(prev_buffered, transition_type="PRE_SET")
            self._write_row(curr_buffered, transition_type="SET")
        else:
            self._write_row(curr_buffered, transition_type=transition)

    def close(self) -> None:
        """Safely flushes and closes open file descriptors."""
        if self._file_handle is not None and not self._file_handle.closed:
            self._file_handle.flush()
            self._file_handle.close()
            self._file_handle = None
            self._csv_writer = None
