"""
Scenario Fixture Loader for Vehicle Tracker Acceptance Testing.
"""

import json
from pathlib import Path
from typing import Dict, List
from src.core.dto import BoundingBox2D


class TrackerScenarioLoader:
    @staticmethod
    def load(file_path: Path) -> dict:
        with open(file_path, "r") as f:
            data = json.load(f)

        frames_dict: Dict[int, List[BoundingBox2D]] = {}
        for frame in data["frames"]:
            idx = frame["frame_idx"]
            frames_dict[idx] = [
                BoundingBox2D(
                    class_id=det["class_id"],
                    class_name=det["class_name"],
                    confidence=float(det["confidence"]),
                    box=tuple(det["box"]),
                )
                for det in frame["detections"]
            ]

        return {
            "name": data["scenario_name"],
            "description": data["description"],
            "frames": frames_dict,
            "ground_truth": data["ground_truth"],
        }
