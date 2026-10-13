"""
Scenario Fixture Loader for Stereo Depth Estimation Acceptance Testing.
Synthesizes calibrated stereo pairs matching scenario definitions.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from src.core.dto import TrackedVehicle


class DepthScenarioLoader:
    @staticmethod
    def _synthesize_stereo_frame(
        width: int = 640,
        height: int = 192,
        objects: list = None,
        scene_mode: str = "normal",
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if scene_mode == "dark":
            return np.zeros((height, width), dtype=np.uint8), np.zeros((height, width), dtype=np.uint8)

        np.random.seed(seed)
        bg_l = np.random.randint(60, 180, (height, width), dtype=np.uint8)
        bg_r = bg_l.copy()

        if objects:
            for obj in objects:
                x1, y1, x2, y2 = obj["box"]
                disp = int(round(obj.get("disparity", 0)))
                tex_type = obj.get("texture", "random")

                box_h = y2 - y1
                box_w = x2 - x1

                if tex_type == "sky_top":
                    patch_tex = np.full((box_h, box_w), 240, dtype=np.uint8)
                    contact_h = max(1, int(box_h * 0.30))
                    patch_tex[-contact_h:, :] = np.random.randint(
                        40, 200, (contact_h, box_w), dtype=np.uint8)
                else:
                    patch_tex = np.random.randint(
                        40, 220, (box_h, box_w), dtype=np.uint8)

                bg_l[y1:y2, x1:x2] = patch_tex

                rx1 = x1 - disp
                rx2 = x2 - disp
                if rx1 >= 0 and rx2 <= width:
                    bg_r[y1:y2, rx1:rx2] = patch_tex
                elif rx1 >= 0:
                    valid_w = width - rx1
                    bg_r[y1:y2, rx1:width] = patch_tex[:, :valid_w]
                elif rx2 > 0:
                    bg_r[y1:y2, 0:rx2] = patch_tex[:, -rx2:]

        return bg_l, bg_r

    @classmethod
    def load(cls, file_path: Path) -> dict:
        with open(file_path, "r") as f:
            data = json.load(f)

        frames_tracks: Dict[int, List[TrackedVehicle]] = {}
        frames_stereo: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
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

            scene_mode = frame.get("scene_mode", "normal")
            objects = frame.get("objects_stereo", [])
            img_l, img_r = cls._synthesize_stereo_frame(
                objects=objects,
                scene_mode=scene_mode,
                seed=42 + idx,
            )
            frames_stereo[idx] = (img_l, img_r)
            frames_gt[idx] = {k: v for k, v in frame.items(
            ) if k not in ("tracks", "objects_stereo")}

        return {
            "name": data["scenario_name"],
            "description": data["description"],
            "frames_tracks": frames_tracks,
            "frames_stereo": frames_stereo,
            "frames_gt": frames_gt,
            "ground_truth": data.get("ground_truth", {}),
        }
