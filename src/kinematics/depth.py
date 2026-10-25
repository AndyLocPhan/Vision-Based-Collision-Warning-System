"""
Stereo Depth Estimation Module.

Computes full-frame Semi-Global Block Matching (SGBM) disparity maps
and estimates robust metric longitudinal distance Z (meters) for tracked
vehicles via occlusion-aware contact-patch filtering and adaptive sampling.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.dto import TrackedVehicle


class StereoDepthEstimator:
    """
    Computes metric distance Z from stereo camera pairs using SGBM disparity.
    Incorporates foreground occlusion masking to resolve vehicle-in-column depth bleed.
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
        occlusion_margin_px: int = 3,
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
            occlusion_margin_px: Boundary padding around foreground boxes to reject SGBM disparity bleed.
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
        self.occlusion_margin_px = int(occlusion_margin_px)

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
        occluding_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Optional[float]:
        """
        Extracts representative median disparity from the lower contact patch.
        If foreground vehicles occlude the contact patch, adaptively samples
        from the lowest unoccluded visible region of the target vehicle.

        Args:
            box: Bounding box tuple (x1, y1, x2, y2).
            disparity_map: Full-frame float32 disparity map (H, W).
            occluding_boxes: List of foreground bounding boxes that overlap this box.

        Returns:
            Median disparity value (px) if valid, otherwise None.
        """
        h_img, w_img = disparity_map.shape[:2]
        x1, y1, x2, y2 = box

        clamped_x1 = max(0, min(x1, w_img - 1))
        clamped_x2 = max(0, min(x2, w_img))
        clamped_y1 = max(0, min(y1, h_img - 1))
        clamped_y2 = max(0, min(y2, h_img))

        box_w = clamped_x2 - clamped_x1
        box_h = clamped_y2 - clamped_y1
        if box_w <= 0 or box_h <= 0:
            return None

        # Create unoccluded visibility mask over the target bounding box
        visible_mask = np.ones((box_h, box_w), dtype=bool)

        if occluding_boxes:
            for ox1, oy1, ox2, oy2 in occluding_boxes:
                # Add margin to eliminate disparity bleed from the foreground object
                pad = self.occlusion_margin_px
                ix1 = max(clamped_x1, ox1 - pad)
                iy1 = max(clamped_y1, oy1 - pad)
                ix2 = min(clamped_x2, ox2 + pad)
                iy2 = min(clamped_y2, oy2 + pad)

                if ix1 < ix2 and iy1 < iy2:
                    loc_x1 = ix1 - clamped_x1
                    loc_x2 = ix2 - clamped_x1
                    loc_y1 = iy1 - clamped_y1
                    loc_y2 = iy2 - clamped_y1
                    visible_mask[loc_y1:loc_y2, loc_x1:loc_x2] = False

        # Extract disparity crop corresponding to this bounding box
        box_disp = disparity_map[clamped_y1:clamped_y2, clamped_x1:clamped_x2]

        # -------------------------------------------------------------
        # Stage 1: Standard Lower Contact Patch (Nominal Case)
        # -------------------------------------------------------------
        patch_local_y1 = max(0, int(box_h * (1.0 - self.contact_patch_ratio)))
        contact_patch_mask = np.zeros_like(visible_mask)
        contact_patch_mask[patch_local_y1:, :] = True

        valid_patch_mask = (
            contact_patch_mask
            & visible_mask
            & (box_disp > self.min_disparity)
            & np.isfinite(box_disp)
        )

        # If lower contact patch is unobstructed, return its median disparity
        if np.sum(valid_patch_mask) >= self.min_valid_pixels:
            return float(np.median(box_disp[valid_patch_mask]))

        # -------------------------------------------------------------
        # Stage 2: Adaptive Unoccluded Sampling (Occlusion Recovery)
        # -------------------------------------------------------------
        # Contact patch is occluded by a lead vehicle. Sample the lowest visible region.
        unoccluded_valid_mask = (
            visible_mask
            & (box_disp > self.min_disparity)
            & np.isfinite(box_disp)
        )

        if np.sum(unoccluded_valid_mask) < self.min_valid_pixels:
            return None

        # Find row indices that contain unoccluded pixels
        row_has_valid = np.any(unoccluded_valid_mask, axis=1)
        valid_rows = np.where(row_has_valid)[0]

        if len(valid_rows) == 0:
            return None

        # Sample from the lower half of available visible rows (closest to pavement)
        mid_row_idx = int(len(valid_rows) * 0.5)
        lower_visible_rows = valid_rows[mid_row_idx:]

        sub_mask = np.zeros_like(unoccluded_valid_mask)
        sub_mask[lower_visible_rows,
                 :] = unoccluded_valid_mask[lower_visible_rows, :]

        selected_disp = box_disp[sub_mask]
        if selected_disp.size >= self.min_valid_pixels:
            return float(np.median(selected_disp))

        # Fallback to all unoccluded pixels if visible region is narrow
        return float(np.median(box_disp[unoccluded_valid_mask]))

    def estimate_track_depths(
        self,
        tracks: List[TrackedVehicle],
        disparity_map: np.ndarray,
    ) -> Dict[int, float]:
        """
        Computes metric longitudinal distance Z for all active tracked vehicles,
        resolving column occlusions dynamically.

        Args:
            tracks: Confirmed active tracks from tracker.
            disparity_map: Full-frame disparity map.

        Returns:
            Dict mapping track_id -> longitudinal distance Z in meters.
        """
        depths: Dict[int, float] = {}

        for track in tracks:
            tx1, ty1, tx2, ty2 = track.box

            # Identify any foreground vehicle tracks occluding this track
            # (Ground plane principle: larger y2 means closer to the camera)
            occluding_boxes = []
            for other in tracks:
                if other.track_id == track.track_id:
                    continue

                ox1, oy1, ox2, oy2 = other.box
                # If 'other' has a lower bottom edge, it is in front of 'track'
                if oy2 > ty2:
                    # Check for 2D bounding box intersection
                    if max(tx1, ox1) < min(tx2, ox2) and max(ty1, oy1) < min(ty2, oy2):
                        occluding_boxes.append((ox1, oy1, ox2, oy2))

            med_disp = self.extract_patch_disparity(
                track.box,
                disparity_map,
                occluding_boxes=occluding_boxes if occluding_boxes else None,
            )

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
            empty_disp = np.zeros(frame_left.shape[:2], dtype=np.float32)
            return {}, empty_disp

        disparity_map = self.compute_disparity_map(frame_left, frame_right)
        track_depths = self.estimate_track_depths(tracks, disparity_map)
        return track_depths, disparity_map
