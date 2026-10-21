"""
Kinematics Calculator Module.

Computes relative longitudinal/lateral velocity and Time-to-Collision (TTC)

"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from src.core.dto import KinematicsData, VehicleSpatialState


class KinematicsCalculator:
    """
    Maintains spatial history buffers for active vehicle tracks and estimates
    relative velocity (v_rel = dZ/dt) and Time-to-Collision (TTC = Z / -v_rel)
    """

    def __init__(
        self,
        window_size: int = 6,
        min_samples: int = 3,
        max_ttc: float = 12.0,
        max_jump_m: float = 2.5,
        closing_thresh_mps: float = 0.15,
    ) -> None:
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.max_ttc = float(max_ttc)
        self.max_jump_m = float(max_jump_m)
        self.closing_thresh_mps = float(closing_thresh_mps)
        # Trajectory buffer: track_id -> deque of (timestamp, x_m, z_m)
        self._history: Dict[int, deque] = {}

    def reset(self) -> None:
        """Purges internal history buffers for video replays and test isolation."""
        self._history.clear()

    def update_trajectories(
        self,
        spatial_states: List[VehicleSpatialState],
        timestamp: float,
    ) -> None:
        """Buffers coordinates for all active tracks and evicts departed tracks."""
        if not spatial_states:
            return

        active_ids: Set[int] = set()

        for state in spatial_states:
            active_ids.add(state.track_id)
            if state.z_m is None or state.x_m is None:
                continue

            if state.track_id not in self._history:
                self._history[state.track_id] = deque(maxlen=self.window_size)

            self._history[state.track_id].append(
                (timestamp, state.x_m, state.z_m))

        # Evict tracks that have left the scene to prevent memory leaks
        stale_ids = [tid for tid in self._history if tid not in active_ids]
        for tid in stale_ids:
            del self._history[tid]

    def _filter_outliers(
        self, times: np.ndarray, x_pts: np.ndarray, z_pts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prunes single-frame optical depth spikes using median residual gating."""
        if len(z_pts) < self.min_samples:
            return times, x_pts, z_pts

        z_med = float(np.median(z_pts))
        valid_mask = np.abs(z_pts - z_med) <= self.max_jump_m

        if np.sum(valid_mask) >= self.min_samples:
            return times[valid_mask], x_pts[valid_mask], z_pts[valid_mask]

        # If outlier rejection leaves fewer than min_samples, signal insufficient data
        return np.array([]), np.array([]), np.array([])

    def _estimate_derivatives(
        self, track_id: int
    ) -> Tuple[Optional[float], Optional[float]]:
        """Calculates vx = dx/dt and vz = dZ/dt via closed-form linear regression."""
        buf = self._history.get(track_id)
        if buf is None or len(buf) < self.min_samples:
            return None, None

        raw_t = np.array([pt[0] for pt in buf], dtype=np.float64)
        raw_x = np.array([pt[1] for pt in buf], dtype=np.float64)
        raw_z = np.array([pt[2] for pt in buf], dtype=np.float64)

        times, x_pts, z_pts = self._filter_outliers(raw_t, raw_x, raw_z)
        if len(times) < self.min_samples:
            return None, None

        dt = times - times[0]
        n = len(times)
        sum_dt = float(np.sum(dt))
        sum_dt_sq = float(np.sum(dt**2))
        denom = (n * sum_dt_sq) - (sum_dt**2)

        # Numerical stability check against zero division
        if abs(denom) < 1e-6:
            return None, None

        v_x = float((n * np.sum(dt * x_pts) - sum_dt * np.sum(x_pts)) / denom)
        v_z = float((n * np.sum(dt * z_pts) - sum_dt * np.sum(z_pts)) / denom)

        return v_x, v_z

    def compute_kinematics(
        self,
        cipv: Optional[VehicleSpatialState],
        timestamp: float,
    ) -> Optional[KinematicsData]:
        """
        Computes longitudinal relative velocity and TTC for the designated CIPV.

        """
        if cipv is None:
            return None

        # Pass through None if upstream distance measurement dropped out
        if cipv.z_m is None:
            return KinematicsData(
                track_id=cipv.track_id,
                distance_z=None,
                v_rel=None,
                ttc=None,
                v_rel_x=None,
                timestamp=timestamp,
            )

        v_x, v_z = self._estimate_derivatives(cipv.track_id)

        # Insufficient history to establish derivative yet
        if v_z is None:
            return KinematicsData(
                track_id=cipv.track_id,
                distance_z=cipv.z_m,
                v_rel=None,
                ttc=None,
                v_rel_x=None,
                timestamp=timestamp,
            )

        # TTC gating: only compute when closing in faster than closing_thresh_mps
        ttc: Optional[float] = None
        if v_z < -self.closing_thresh_mps:
            raw_ttc = cipv.z_m / (-v_z)
            ttc = float(min(raw_ttc, self.max_ttc))

        return KinematicsData(
            track_id=cipv.track_id,
            distance_z=cipv.z_m,
            v_rel=v_z,
            ttc=ttc,
            v_rel_x=v_x,
            timestamp=timestamp,
        )
