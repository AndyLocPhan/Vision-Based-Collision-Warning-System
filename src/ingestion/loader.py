from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
from src.core.dto import StereoFramePair


class StereoFrameLoader:
    """
    Ingests synchronized stereo image sequences.
    Preserves original timestamp ground-truth and handles missing timestamp files
    by referencing companion channel hardware timing to eliminate cumulative clock drift.
    """

    def __init__(
        self,
        left_source: str,
        right_source: str,
        fps: float = 10.0,
        sync_tolerance_sec: float = 0.030,
    ):
        self.left_base = Path(left_source)
        self.right_base = Path(right_source)
        self.fps = fps
        self.frame_interval = 1.0 / fps
        self.sync_tolerance = sync_tolerance_sec
        self.current_pair_idx = 0

        # 1. Resolve image paths for both channels
        self.left_files = self._get_image_files(self.left_base)
        self.right_files = self._get_image_files(self.right_base)

        if not self.left_files:
            raise FileNotFoundError(
                f"No valid image files found in left source: {self.left_base}")
        if not self.right_files:
            raise FileNotFoundError(
                f"No valid image files found in right source: {self.right_base}")

        # 2. Parse raw timestamps from file
        left_raw_ts = self._load_timestamps_file(self.left_base)
        right_raw_ts = self._load_timestamps_file(self.right_base)

        # 3. Repair/Impute timestamps per channel using companion cross-referencing
        left_timestamps = self._repair_timestamps(
            raw_timestamps=left_raw_ts,
            target_count=len(self.left_files),
            companion_timestamps=right_raw_ts,
            channel_name="Left",
        )
        right_timestamps = self._repair_timestamps(
            raw_timestamps=right_raw_ts,
            target_count=len(self.right_files),
            companion_timestamps=left_timestamps,
            channel_name="Right",
        )

        left_items = list(zip(left_timestamps, self.left_files))
        right_items = list(zip(right_timestamps, self.right_files))

        # 4. Temporally match pairs within tolerance
        self.synchronized_pairs: List[Tuple[Path, Path, float]] = self._match_stereo_pairs(
            left_items, right_items, self.sync_tolerance
        )

        dropped_left = len(left_items) - len(self.synchronized_pairs)
        dropped_right = len(right_items) - len(self.synchronized_pairs)

        print(
            f"[INFO] Stereo stream initialized: "
            f"{len(self.synchronized_pairs)} synchronized pairs formed. "
            f"(Dropped/Unmatched: Left={dropped_left}, Right={dropped_right})"
        )

    def _resolve_image_dir(self, path: Path) -> Path:
        """Resolves target directory to the folder containing image files."""
        if not path.exists():
            raise NotADirectoryError(f"Directory not found: {path}")
        if (path / "data").is_dir():
            return path / "data"
        if path.is_dir():
            return path
        raise NotADirectoryError(f"Path is not a valid directory: {path}")

    def _get_image_files(self, base_path: Path) -> List[Path]:
        """Scans and sorts all valid image files."""
        img_dir = self._resolve_image_dir(base_path)
        valid_exts = {".png", ".jpg", ".jpeg"}
        return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in valid_exts])

    def _load_timestamps_file(self, base_path: Path) -> Optional[List[float]]:
        """Parses KITTI timestamps.txt into floating-point Unix timestamps."""
        ts_path = base_path / "timestamps.txt"
        if not ts_path.is_file() and base_path.name == "data":
            ts_path = base_path.parent / "timestamps.txt"

        if not ts_path.is_file():
            return None

        timestamps: List[float] = []
        with open(ts_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    dt = datetime.strptime(line[:-3], "%Y-%m-%d %H:%M:%S.%f")
                    timestamps.append(dt.timestamp())
                except ValueError:
                    try:
                        timestamps.append(float(line))
                    except ValueError:
                        continue
        return timestamps if timestamps else None

    def _repair_timestamps(
        self,
        raw_timestamps: Optional[List[float]],
        target_count: int,
        companion_timestamps: Optional[List[float]],
        channel_name: str,
    ) -> List[float]:
        """
        Fills missing timestamps using empirical sensor rates or companion channel mirroring,
        preventing cumulative drift against idealized frame intervals.
        """
        # Case A: Entire timestamp file is missing for this channel
        if not raw_timestamps:
            if companion_timestamps and len(companion_timestamps) > 0:
                # If frame counts match exactly, mirror the companion channel's synchronized clock
                if target_count == len(companion_timestamps):
                    print(
                        f"[WARN] No timestamps found for {channel_name} channel. "
                        f"Mirroring {target_count} timestamps from companion camera."
                    )
                    return list(companion_timestamps)

                # If frame counts differ, derive the real empirical delta t from companion camera
                if len(companion_timestamps) > 1:
                    empirical_dt = (companion_timestamps[-1] - companion_timestamps[0]) / (
                        len(companion_timestamps) - 1
                    )
                else:
                    empirical_dt = self.frame_interval

                start_t = companion_timestamps[0]
                print(
                    f"[WARN] No timestamps found for {channel_name} channel. "
                    f"Synthesizing {target_count} frames using companion empirical dt "
                    f"({empirical_dt:.4f}s)."
                )
                return [start_t + i * empirical_dt for i in range(target_count)]

            # Neither channel has timestamps; synthesize from zero using nominal rate
            print(
                f"[WARN] No timestamps available for any channel. "
                f"Synthesizing {target_count} frames at nominal {self.fps} FPS."
            )
            return [i * self.frame_interval for i in range(target_count)]

        # Case B: Timestamps already match image count
        if len(raw_timestamps) == target_count:
            return raw_timestamps

        # Case C: Excess timestamps
        if len(raw_timestamps) > target_count:
            print(
                f"[WARN] {channel_name} has excess timestamps "
                f"({len(raw_timestamps)} vs {target_count}). Truncating."
            )
            return raw_timestamps[:target_count]

        # Case D: Missing individual timestamps
        missing_count = target_count - len(raw_timestamps)

        # Collect uncorrupted step deltas across both channels to establish true empirical dt
        valid_deltas = []
        for ts_list in (raw_timestamps, companion_timestamps):
            if ts_list and len(ts_list) > 1:
                valid_deltas.extend([
                    ts_list[i + 1] - ts_list[i]
                    for i in range(len(ts_list) - 1)
                    if 0.5 * self.frame_interval <= (ts_list[i + 1] - ts_list[i]) <= 1.5 * self.frame_interval
                ])

        empirical_dt = (
            sum(valid_deltas) / len(valid_deltas)
            if valid_deltas
            else self.frame_interval
        )

        print(
            f"[WARN] {channel_name} missing {missing_count} timestamp(s). "
            f"Imputing with cross-referencing and empirical step ({empirical_dt:.4f}s)."
        )

        repaired = [raw_timestamps[0]]
        raw_idx = 1

        # Interpolate internal gaps with companion cross-check
        while raw_idx < len(raw_timestamps) and missing_count > 0:
            next_t = raw_timestamps[raw_idx]
            gap = next_t - repaired[-1]

            if gap >= 1.5 * empirical_dt:
                missing_steps = int(round(gap / empirical_dt)) - 1
                for _ in range(max(1, missing_steps)):
                    expected_t = repaired[-1] + empirical_dt

                    # Cross-check if companion channel has a valid timestamp near this time
                    companion_match = None
                    if companion_timestamps:
                        for c_t in companion_timestamps:
                            if abs(c_t - expected_t) <= self.sync_tolerance:
                                companion_match = c_t
                                break

                    # Use physical hardware companion timestamp if available; otherwise interpolate
                    repaired.append(
                        companion_match if companion_match is not None else expected_t)
                    missing_count -= 1
                    if missing_count == 0:
                        break
            else:
                repaired.append(next_t)
                raw_idx += 1

        while raw_idx < len(raw_timestamps):
            repaired.append(raw_timestamps[raw_idx])
            raw_idx += 1

        # Extrapolate trailing timestamps
        while len(repaired) < target_count:
            repaired.append(repaired[-1] + empirical_dt)

        return repaired

    def _match_stereo_pairs(
        self,
        left_items: List[Tuple[float, Path]],
        right_items: List[Tuple[float, Path]],
        tolerance: float,
    ) -> List[Tuple[Path, Path, float]]:
        """Matches left and right frames where |t_left - t_right| <= tolerance."""
        i = 0
        j = 0
        matched: List[Tuple[Path, Path, float]] = []

        while i < len(left_items) and j < len(right_items):
            t_left, path_left = left_items[i]
            t_right, path_right = right_items[j]
            time_diff = t_left - t_right

            if abs(time_diff) <= tolerance:
                matched.append((path_left, path_right, t_left))
                i += 1
                j += 1
            elif time_diff < -tolerance:
                # Left frame occurred earlier; advance left
                i += 1
            else:
                # Right frame occurred earlier; advance right
                j += 1

        return matched

    def get_next_frame(self) -> Optional[StereoFramePair]:
        """Reads and returns the next synchronized stereo frame pair."""
        if self.current_pair_idx >= len(self.synchronized_pairs):
            return None

        left_path, right_path, timestamp = self.synchronized_pairs[self.current_pair_idx]
        left_frame = cv2.imread(str(left_path))
        right_frame = cv2.imread(str(right_path))

        if left_frame is None or right_frame is None:
            print(
                f"[ERROR] Corrupted image file at index {self.current_pair_idx}. Skipping.")
            self.current_pair_idx += 1
            return None

        frame_pair = StereoFramePair(
            frame_id=self.current_pair_idx,
            timestamp=timestamp,
            left_frame=left_frame,
            right_frame=right_frame,
            is_valid=True,
        )
        self.current_pair_idx += 1
        return frame_pair

    def reset(self) -> None:
        """Resets sequence pointer to the beginning."""
        self.current_pair_idx = 0

    def __len__(self) -> int:
        return len(self.synchronized_pairs)
