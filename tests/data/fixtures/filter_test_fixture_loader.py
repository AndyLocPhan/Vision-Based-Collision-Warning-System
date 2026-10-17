"""
Scenario Fixture Loader for In-Lane Relevance Filter Acceptance Testing.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional
from src.core.dto import TrackedVehicle


class FilterScenarioLoader:
    @classmethod
    def load(cls, file_path: Path) -> dict:
        with open(file_path, "r") as f:
            data = json.load(f)

        frames_tracks: Dict[int, List[TrackedVehicle]] = {}
        frames_depths: Dict[int, Dict[int, Optional[float]]] = {}
        frames_gt: Dict[int, dict] = {}

        for frame in data["frames"]:
            idx = frame["frame_idx"]
            frames_tracks[idx] = [
                TrackedVehicle(
                    track_id=t["track_id"],
                    class_id=t["class_id"],
                    class_name=t["class_name"],
                    confidence=float(t["confidence"]),
                    box=tuple(t["box"]),
                    is_confirmed=t.get("is_confirmed", True),
                )
                for t in frame.get("tracks", [])
            ]

            raw_depths = frame.get("track_depths", {})
            depths_dict: Dict[int, Optional[float]] = {}
            for k, v in raw_depths.items():
                depths_dict[int(k)] = float(v) if v is not None else None
            frames_depths[idx] = depths_dict

            frames_gt[idx] = {
                k: v for k, v in frame.items() if k not in ("tracks", "track_depths")
            }

        return {
            "name": data["scenario_name"],
            "description": data["description"],
            "frames_tracks": frames_tracks,
            "frames_depths": frames_depths,
            "frames_gt": frames_gt,
            "ground_truth": data.get("ground_truth", {}),
        }
