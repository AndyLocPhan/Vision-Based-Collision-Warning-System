from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from src.core.dto import StereoFramePair


class StereoFramePreprocessor:
    """
    Parses KITTI calibration, computes stereo rectification maps, and resizes
    frames to a fixed (640, 192) resolution for YOLO inference.
    """

    # Target 640x192 size for feeding into YOLO network
    TARGET_SIZE: Tuple[int, int] = (640, 192)  # (Width, Height)

    def __init__(self, calib_file_path: Optional[str] = None):
        if not calib_file_path:
            raise ValueError(
                "calib_file_path must be provided and cannot be empty.")
        self.left_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.right_maps: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.calib_data: Dict[str, np.ndarray] = {}
        self.fx: Optional[float] = None
        self.cx: Optional[float] = None
        self.baseline: Optional[float] = None

        if calib_file_path:
            self._init_rectification(calib_file_path)

    def _parse_kitti_calib(self, filepath: Path) -> Dict[str, np.ndarray]:
        """Parses KITTI calib.txt into numeric NumPy arrays."""
        if not filepath.is_file():
            raise FileNotFoundError(
                f"Calibration file not found: {filepath.resolve()}")

        calib_data = {}
        with open(filepath, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or ":" not in line:
                    continue

                key, values = line.split(":", 1)
                key = key.strip()

                try:
                    numbers = [float(v) for v in values.strip().split() if v]
                except ValueError:
                    # Skips non-numeric metadata rows (e.g., 'calib_time: 09-Jan-2012')
                    continue

                if numbers:
                    calib_data[key] = np.array(numbers, dtype=np.float64)

        return calib_data

    def _init_rectification(self, calib_path_str: str) -> None:
        """Computes OpenCV undistortion and rectification coordinate maps."""
        calib_file = Path(calib_path_str)
        calib = self._parse_kitti_calib(calib_file)

        required_keys = ("P_rect_02", "P_rect_03",
                         "K_02", "K_03", "D_02", "D_03")
        if any(k not in calib for k in required_keys):
            raise ValueError(
                "Missing essential projection/distortion matrices in calib file.")

        img_size = (int(calib["S_rect_02"][0]), int(calib["S_rect_02"][1]))

        k_left = calib["K_02"].reshape((3, 3))
        d_left = calib["D_02"]
        r_rect_left = calib["R_rect_02"].reshape((3, 3))
        p_rect_left = calib["P_rect_02"].reshape((3, 4))

        k_right = calib["K_03"].reshape((3, 3))
        d_right = calib["D_03"]
        r_rect_right = calib["R_rect_03"].reshape((3, 3))
        p_rect_right = calib["P_rect_03"].reshape((3, 4))

        self.left_maps = cv2.initUndistortRectifyMap(
            k_left, d_left, r_rect_left, p_rect_left, img_size, cv2.CV_32FC1
        )
        self.right_maps = cv2.initUndistortRectifyMap(
            k_right, d_right, r_rect_right, p_rect_right, img_size, cv2.CV_32FC1
        )

    def rectify(
        self, left_img: np.ndarray, right_img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Applies horizontal epipolar rectification to stereo pair."""
        if self.left_maps is not None and self.right_maps is not None:
            rect_left = cv2.remap(
                left_img, self.left_maps[0], self.left_maps[1], cv2.INTER_LINEAR
            )
            rect_right = cv2.remap(
                right_img, self.right_maps[0], self.right_maps[1], cv2.INTER_LINEAR
            )
            return rect_left, rect_right
        return left_img, right_img

    def resize(
        self, left_img: np.ndarray, right_img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resizes images to the fixed TARGET_SIZE for YOLO detection."""
        res_left = cv2.resize(left_img, self.TARGET_SIZE,
                              interpolation=cv2.INTER_LINEAR)
        res_right = cv2.resize(right_img, self.TARGET_SIZE,
                               interpolation=cv2.INTER_LINEAR)
        return res_left, res_right

    def process_pair(self, pair: StereoFramePair) -> StereoFramePair:
        """Executes rectification and resizing."""

        if not isinstance(pair, StereoFramePair):
            raise TypeError(
                f"Expected StereoFramePair instance, got {type(pair).__name__}"
            )

        rect_l, rect_r = self.rectify(pair.left_frame, pair.right_frame)
        final_l, final_r = self.resize(rect_l, rect_r)

        return StereoFramePair(
            frame_id=pair.frame_id,
            timestamp=pair.timestamp,
            left_frame=final_l,
            right_frame=final_r,
            is_valid=pair.is_valid,
        )
