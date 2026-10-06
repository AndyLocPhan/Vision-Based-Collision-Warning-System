"""
In-Lane Relevance and Closest In-Path Vehicle (CIPV) Filter.

"""

from typing import Dict, List, Optional, Tuple
from src.core.dto import TrackedVehicle, VehicleSpatialState


class InLaneRelevanceFilter:
    """
    Evaluates tracked vehicle spatial positions relative to the ego-vehicle
    travel corridor to isolate in-path targets and designate the CIPV.
    """

    def __init__(
        self,
        fx: float,
        cx: float,
        lane_width: float = 3.60,
        lateral_offset: float = 0.0,
        min_depth: float = 1.5,
        max_depth: float = 80.0,
        lateral_margin: float = 0.10,
        min_overlap_ratio: float = 0.20,
        min_overlap_m: float = 0.40,
        enable_range_taper: bool = True,
    ) -> None:
        self.fx = float(fx)
        self.cx = float(cx)
        self.lane_width = float(lane_width)
        self.lateral_offset = float(lateral_offset)
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)
        self.lateral_margin = float(lateral_margin)
        self.min_overlap_ratio = float(min_overlap_ratio)
        self.min_overlap_m = float(min_overlap_m)
        self.enable_range_taper = bool(enable_range_taper)

    def calculate_lateral_position(
        self,
        box: Tuple[int, int, int, int],
        z_m: float,
    ) -> float:
        """
        Computes physical lateral position X (meters) from bounding box center.
        Positive X is to the right; negative X is to the left.
        """
        x1, _, x2, _ = box
        u_center = (x1 + x2) / 2.0
        return float(((u_center - self.cx) * z_m) / self.fx)

    def calculate_lateral_bounds(
        self,
        box: Tuple[int, int, int, int],
        z_m: float,
    ) -> Tuple[float, float, float]:
        """
        Computes physical lateral bounds [x_min, x_max] and center (meters).
        """
        x1, _, x2, _ = box
        x1_m = float(((x1 - self.cx) * z_m) / self.fx)
        x2_m = float(((x2 - self.cx) * z_m) / self.fx)
        x_min = min(x1_m, x2_m)
        x_max = max(x1_m, x2_m)
        x_center = (x_min + x_max) / 2.0
        return x_min, x_max, x_center

    def get_corridor_boundaries(self, z_m: float) -> Tuple[float, float]:
        """
        Computes corridor lateral bounds [left, right] at longitudinal distance z_m.
        Applies a progressive taper at longer ranges to prevent curved road leakage.
        """
        effective_width = self.lane_width

        if self.enable_range_taper and z_m > 20.0:
            taper = min(0.70, (z_m - 20.0) * 0.02)
            effective_width = max(2.40, self.lane_width - taper)

        half_w = (effective_width / 2.0) + self.lateral_margin
        left_b = -half_w + self.lateral_offset
        right_b = half_w + self.lateral_offset
        return left_b, right_b

    def is_vehicle_in_corridor(
        self,
        x_min: float,
        x_max: float,
        z_m: float,
    ) -> bool:
        """
        Checks whether vehicle footprint intrudes into the ego corridor.
        Requires either a minimum overlap ratio or substantial penetration depth.
        """
        left_b, right_b = self.get_corridor_boundaries(z_m)
        vehicle_width = max(1e-3, x_max - x_min)

        overlap_start = max(x_min, left_b)
        overlap_end = min(x_max, right_b)
        overlap_m = max(0.0, overlap_end - overlap_start)

        overlap_ratio = overlap_m / vehicle_width
        return (overlap_ratio >= self.min_overlap_ratio) or (
            overlap_m >= self.min_overlap_m
        )

    def _resolve_occlusion_and_select_cipv(
        self,
        candidates: List[dict],
    ) -> Optional[int]:
        """
        Selects the single closest in-path vehicle while filtering out occluded targets.
        """
        if not candidates:
            return None

        # Sort candidates primarily by forward depth Z
        sorted_candidates = sorted(candidates, key=lambda c: c["z_m"])
        best = sorted_candidates[0]

        # Verify against foreground occlusion: if another candidate has a lower bottom edge
        # (larger y2) and overlaps horizontally, that candidate is physically in front on the road.
        for other in sorted_candidates[1:]:
            bx1, _, bx2, by2 = best["track"].box
            ox1, _, ox2, oy2 = other["track"].box

            # Check horizontal overlap in 2D image coordinates
            overlap_w = max(0, min(bx2, ox2) - max(bx1, ox1))
            min_box_w = min(bx2 - bx1, ox2 - ox1)

            if min_box_w > 0 and (overlap_w / min_box_w) > 0.40:
                # The 'other' car's base is significantly lower in the frame (> 15 px)
                # meaning it is physically in the foreground, despite noisy stereo depth.
                if oy2 > (by2 + 15):
                    best = other

        return best["track"].track_id

    def filter_vehicles(
        self,
        tracks: List[TrackedVehicle],
        track_depths: Dict[int, Optional[float]],
    ) -> Tuple[List[VehicleSpatialState], Optional[VehicleSpatialState]]:
        """
        Processes active tracks and estimated depths to determine corridor occupancy.
        Exclusively marks only the single closest vehicle as in-path (CIPV).

        Returns:
            spatial_states: Evaluated states for all tracked vehicles.
            cipv: The single Closest In-Path Vehicle, or None if corridor is clear.
        """
        spatial_states: List[VehicleSpatialState] = []
        cipv: Optional[VehicleSpatialState] = None

        evaluated_records = []
        in_corridor_candidates = []

        # Pass 1: Compute metric lateral bounds and collect in-corridor candidates
        for trk in tracks:
            z_val = track_depths.get(trk.track_id)

            if z_val is None or not (self.min_depth <= z_val <= self.max_depth):
                evaluated_records.append({
                    "track": trk,
                    "z_m": z_val,
                    "x_m": None,
                    "is_in_corridor": False,
                })
                continue

            x_min, x_max, x_center = self.calculate_lateral_bounds(
                trk.box, z_val)
            is_in_corridor = self.is_vehicle_in_corridor(x_min, x_max, z_val)

            rec = {
                "track": trk,
                "z_m": z_val,
                "x_m": x_center,
                "is_in_corridor": is_in_corridor,
            }
            evaluated_records.append(rec)

            if is_in_corridor:
                in_corridor_candidates.append(rec)

        # select the single true closest lead track ID
        best_track_id = self._resolve_occlusion_and_select_cipv(
            in_corridor_candidates)

        # Pass 2: Exclusively mark only the single closest candidate as in-path
        for record in evaluated_records:
            trk = record["track"]
            is_closest_lead = (
                (trk.track_id == best_track_id)
                if best_track_id is not None
                else False
            )

            state = VehicleSpatialState(
                track_id=trk.track_id,
                class_name=trk.class_name,
                box=trk.box,
                z_m=record["z_m"],
                x_m=record["x_m"],
                is_in_path=is_closest_lead,
                is_cipv=is_closest_lead,
            )
            spatial_states.append(state)

            if is_closest_lead:
                cipv = state

        return spatial_states, cipv
