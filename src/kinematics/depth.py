"""
Stereo Depth Estimation Module.

Computes full-frame Semi-Global Block Matching (SGBM) disparity maps
and estimates robust metric longitudinal distance Z (meters) for tracked
vehicles via contact-patch filtering and median central tendency.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.dto import TrackedVehicle


class StereoDepthEstimator:
    """
    Computes metric distance Z from stereo camera pairs using SGBM disparity.
    """

    def __init__(
        self,
        fx: float,
        baseline: float,
        min_disparity: float = 0.5,
        contact_patch_ratio: float = 0.30,
        min_depth: float = 1.5,
        max_depth: float = 80.0,
        min_valid_pixels: int = 15,
        num_disparities: int = 128,
        block_size: int = 5,
    ) -> None:
        """
        Args:
            fx: Horizontal focal length in pixels.
            baseline: Physical stereo baseline distance in meters.
            min_disparity: Minimum disparity threshold (px) to reject untextured/sky regions.
            contact_patch_ratio: Fraction of bounding box height from bottom representing contact patch.
            min_depth: Minimum credible distance (meters).
            max_depth: Maximum credible operational range (meters).
            min_valid_pixels: Minimum number of valid disparity pixels required to accept depth.
            num_disparities: Search range for SGBM (must be divisible by 16).
            block_size: Matched block size for SGBM (odd integer >= 3).
        """
        if fx <= 0.0:
            raise ValueError(f"Focal length fx must be positive, got {fx}")
        if baseline <= 0.0:
            raise ValueError(f"Baseline must be positive, got {baseline}")
        if not (0.0 < contact_patch_ratio <= 1.0):
            raise ValueError(
                f"contact_patch_ratio must be in (0, 1], got {contact_patch_ratio}")
        if num_disparities % 16 != 0:
            raise ValueError(
                f"num_disparities must be a multiple of 16, got {num_disparities}")
        if block_size % 2 == 0 or block_size < 3:
            raise ValueError(
                f"block_size must be an odd integer >= 3, got {block_size}")

        self.fx = float(fx)
        self.baseline = float(baseline)
        self.min_disparity = float(min_disparity)
        self.contact_patch_ratio = float(contact_patch_ratio)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.min_valid_pixels = int(min_valid_pixels)

        # Precompute focal-baseline product: Z = fB / d
        self._fb_product = self.fx * self.baseline

        # Initialize OpenCV Semi-Global Block Matching (SGBM)
        p1 = 8 * 3 * (block_size ** 2)
        p2 = 32 * 3 * (block_size ** 2)
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute_disparity_map(
        self,
        frame_left: np.ndarray,
        frame_right: np.ndarray,
    ) -> np.ndarray:
        """
        Executes SGBM once across full rectified image frames.

        Args:
            frame_left: Left camera image, shape (H, W) or (H, W, 3).
            frame_right: Right camera image, shape (H, W) or (H, W, 3).

        Returns:
            disparity_map: Dense float32 disparity array in pixels, shape (H, W).
        """
        img_l = (
            cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
            if frame_left.ndim == 3
            else frame_left
        )
        img_r = (
            cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)
            if frame_right.ndim == 3
            else frame_right
        )

        # Raw output is CV_16S (signed 16-bit) with 4 fractional bits (scaled by 16)
        raw_disp = self.matcher.compute(img_l, img_r)

        # Convert fixed-point to true floating-point disparity in pixels
        disparity_map = raw_disp.astype(np.float32) / 16.0
        return disparity_map

    def extract_patch_disparity(
        self,
        box: Tuple[int, int, int, int],
        disparity_map: np.ndarray,
    ) -> Optional[float]:
        """
        Extracts representative median disparity from the lower contact patch.

        Args:
            box: Bounding box tuple (x1, y1, x2, y2).
            disparity_map: Full-frame float32 disparity map (H, W).

        Returns:
            Median disparity value (px) if valid, otherwise None.
        """
        h_img, w_img = disparity_map.shape[:2]
        x1, y1, x2, y2 = box

        # Spatial clamp to image boundary
        clamped_x1 = max(0, min(x1, w_img - 1))
        clamped_x2 = max(0, min(x2, w_img))
        clamped_y1 = max(0, min(y1, h_img - 1))
        clamped_y2 = max(0, min(y2, h_img))

        box_w = clamped_x2 - clamped_x1
        box_h = clamped_y2 - clamped_y1
        if box_w <= 0 or box_h <= 0:
            return None

        # Isolate lower contact patch (avoid rear window transparency and sky)
        patch_y1 = max(clamped_y1, int(
            clamped_y2 - box_h * self.contact_patch_ratio))
        patch_y2 = clamped_y2

        patch = disparity_map[patch_y1:patch_y2, clamped_x1:clamped_x2]

        # Filter untextured regions, negative matches, and background infs
        valid_mask = (patch > self.min_disparity) & np.isfinite(patch)
        valid_disp = patch[valid_mask]

        if valid_disp.size < self.min_valid_pixels:
            return None

        return float(np.median(valid_disp))

    def estimate_track_depths(
        self,
        tracks: List[TrackedVehicle],
        disparity_map: np.ndarray,
    ) -> Dict[int, float]:
        """
        Computes metric longitudinal distance Z for all active tracked vehicles.

        Args:
            tracks: Confirmed active tracks from tracker.
            disparity_map: Precomputed or newly computed full-frame disparity map.

        Returns:
            Dict mapping track_id -> longitudinal distance Z in meters.
        """
        depths: Dict[int, float] = {}

        for track in tracks:
            med_disp = self.extract_patch_disparity(track.box, disparity_map)
            if med_disp is None or med_disp <= 0.0:
                continue

            z = self._fb_product / med_disp

            # Range gating: enforce credible operational limits
            if self.min_depth <= z <= self.max_depth:
                depths[track.track_id] = float(z)

        return depths

    def process_frame(
        self,
        tracks: List[TrackedVehicle],
        frame_left: np.ndarray,
        frame_right: np.ndarray,
    ) -> Tuple[Dict[int, float], np.ndarray]:
        """
        End-to-end execution: computes SGBM disparity only if tracks are present,
        then estimates distances.

        Returns:
            Tuple of (track_depths dictionary, full disparity map).
        """
        if not tracks:
            # Return empty mapping and empty disparity placeholder
            empty_disp = np.zeros(frame_left.shape[:2], dtype=np.float32)
            return {}, empty_disp

        disparity_map = self.compute_disparity_map(frame_left, frame_right)
        track_depths = self.estimate_track_depths(tracks, disparity_map)
        return track_depths, disparity_map
