"""
Vehicle Tracking Module using the ByteTrack multi-object tracking algorithm.

"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.core.dto import BoundingBox2D, TrackedVehicle


class TrackState(Enum):
    """Lifecycle states of an object track."""

    TENTATIVE = 1
    CONFIRMED = 2
    LOST = 3
    REMOVED = 4


class KalmanBoxTracker:
    """
    2D Kalman Filter for tracking bounding box geometry [x_center, y_center, aspect_ratio, height].

    State vector: [x_c, y_c, a, h, vx_c, vy_c, va, vh]^T
    Measurement vector: [x_c, y_c, a, h]^T
    """

    def __init__(self, bbox: Tuple[int, int, int, int]):
        # State vector dimension: 8, Measurement vector dimension: 4
        self.dim_x = 8
        self.dim_z = 4

        # Transition matrix (constant velocity model)
        self.F = np.eye(self.dim_x)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        # Measurement matrix
        self.H = np.eye(self.dim_z, self.dim_x)

        # State covariance matrix
        self.P = np.eye(self.dim_x) * 10.0
        for i in range(4, 8):
            self.P[i, i] *= 10.0

        # Process noise covariance
        self.Q = np.eye(self.dim_x)
        self.Q[:4, :4] *= 1.0
        self.Q[4:, 4:] *= 0.01

        # Measurement noise covariance
        self.R = np.eye(self.dim_z) * 1.0

        # Initialize state estimate
        self.x = np.zeros((self.dim_x, 1))
        self.x[:4] = self._bbox_to_z(bbox)

    @staticmethod
    def _bbox_to_z(bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Converts [x1, y1, x2, y2] to [x_center, y_center, aspect_ratio, height]."""
        x1, y1, x2, y2 = bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        x_c = float(x1) + w / 2.0
        y_c = float(y1) + h / 2.0
        aspect = w / h
        return np.array([[x_c], [y_c], [aspect], [h]])

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> Tuple[int, int, int, int]:
        """Converts [x_center, y_center, aspect_ratio, height] to [x1, y1, x2, y2]."""
        x_c, y_c, aspect, h = float(z[0, 0]), float(
            z[1, 0]), float(z[2, 0]), float(z[3, 0])
        h = max(1.0, h)
        aspect = max(1e-2, aspect)
        w = aspect * h
        x1 = int(round(x_c - w / 2.0))
        y1 = int(round(y_c - h / 2.0))
        x2 = int(round(x_c + w / 2.0))
        y2 = int(round(y_c + h / 2.0))
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)

    def predict(self) -> Tuple[int, int, int, int]:
        """Projects state and error covariance ahead by one time step."""
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0

        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self._z_to_bbox(self.x[:4])

    def update(self, bbox: Tuple[int, int, int, int]) -> None:
        """Updates state vector with incoming measurement."""
        z = self._bbox_to_z(bbox)
        y = z - np.dot(self.H, self.x)
        s = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        k = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(s))
        self.x = self.x + np.dot(k, y)
        identity = np.eye(self.dim_x)
        self.P = np.dot(identity - np.dot(k, self.H), self.P)

    def get_current_bbox(self) -> Tuple[int, int, int, int]:
        """Returns the current state mapped to bounding box integer coordinates."""
        return self._z_to_bbox(self.x[:4])


class SingleTrack:
    """Represents an individual vehicle track."""

    _confirmed_count = 0

    def __init__(self, detection: BoundingBox2D, min_confirm_hits: int = 2):
        self.kf = KalmanBoxTracker(detection.box)
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence
        self.box = detection.box
        self.hits = 1
        self.time_since_update = 0
        self.age = 1

        # Assign confirmed ID only if 1-hit confirmation is configured
        if min_confirm_hits <= 1:
            SingleTrack._confirmed_count += 1
            self.track_id = SingleTrack._confirmed_count
            self.state = TrackState.CONFIRMED
        else:
            self.track_id = -1
            self.state = TrackState.TENTATIVE

    def predict(self) -> Tuple[int, int, int, int]:
        """Advances track state using Kalman prediction."""
        self.box = self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.box

    def update(self, detection: BoundingBox2D, min_confirm_hits: int = 2) -> None:
        """Corrects state using matching detection and confirms persistent ID."""
        self.kf.update(detection.box)
        self.box = self.kf.get_current_bbox()
        self.class_id = detection.class_id
        self.class_name = detection.class_name
        self.confidence = detection.confidence
        self.hits += 1
        self.time_since_update = 0

        # Promote tentative track to confirmed and assign monotonic sequence ID
        if self.state == TrackState.TENTATIVE and self.hits >= min_confirm_hits:
            SingleTrack._confirmed_count += 1
            self.track_id = SingleTrack._confirmed_count
            self.state = TrackState.CONFIRMED
        elif self.state == TrackState.LOST:
            self.state = TrackState.CONFIRMED

    def mark_missed(self, max_lost_frames: int) -> None:
        """Registers a missed frame and marks lost/removed if threshold exceeded."""
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.REMOVED
        elif self.time_since_update > max_lost_frames:
            self.state = TrackState.REMOVED
        else:
            self.state = TrackState.LOST


class IVehicleTracker(ABC):
    """Abstract interface defining the contract for vehicle tracking modules."""

    @abstractmethod
    def update(self, detections: List[BoundingBox2D]) -> List[TrackedVehicle]:
        """
        Updates tracked targets using current frame detections.

        Args:
            detections: List of BoundingBox2D objects from vehicle detector.

        Returns:
            List of TrackedVehicle objects currently confirmed and active.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Resets tracker state and track history."""
        pass


class ByteVehicleTracker(IVehicleTracker):
    """
    ByteTrack implementation for multi-vehicle association and tracking.

    Performs dual-stage association:
      Stage 1: Associates high-confidence detections with active tracks.
      Stage 2: Associates remaining low-confidence detections with unmatched tracks.
    """

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.10,
        match_thresh: float = 0.70,
        max_lost_frames: int = 15,
        min_confirm_hits: int = 2,
    ):
        if not (0.0 < low_thresh < high_thresh <= 1.0):
            raise ValueError(
                f"Invalid thresholds: expected 0.0 < low ({low_thresh}) < "
                f"high ({high_thresh}) <= 1.0"
            )
        if not (0.0 < match_thresh <= 1.0):
            raise ValueError(
                f"match_thresh must be in (0, 1], got {match_thresh}")
        if max_lost_frames < 1:
            raise ValueError(
                f"max_lost_frames must be >= 1, got {max_lost_frames}")
        if min_confirm_hits < 1:
            raise ValueError(
                f"min_confirm_hits must be >= 1, got {min_confirm_hits}")

        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_lost_frames = max_lost_frames
        self.min_confirm_hits = min_confirm_hits

        self.tracks: List[SingleTrack] = []
        self.frame_count: int = 0

    def reset(self) -> None:
        """Clears all track states and resets ID counter."""
        self.tracks.clear()
        self.frame_count = 0
        SingleTrack._confirmed_count = 0

    @staticmethod
    def _validate_inputs(detections: List[BoundingBox2D]) -> None:
        """Defensively validates input detection list structure and geometry."""
        if not isinstance(detections, list):
            raise TypeError(
                f"Detections payload must be a list, got {type(detections).__name__}"
            )

        for idx, det in enumerate(detections):
            if not isinstance(det, BoundingBox2D):
                raise TypeError(
                    f"Element at index {idx} must be a BoundingBox2D instance, "
                    f"got {type(det).__name__}"
                )

            if not isinstance(det.box, (tuple, list)) or len(det.box) != 4:
                raise ValueError(
                    f"Element at index {idx} contains malformed box tuple: {det.box}"
                )

            x1, y1, x2, y2 = det.box
            if not (all(isinstance(coord, int) for coord in (x1, y1, x2, y2))):
                raise TypeError(
                    f"Element at index {idx} box coordinates must be integers, got {det.box}"
                )

            if x1 >= x2 or y1 >= y2:
                raise ValueError(
                    f"Invalid bounding box boundaries at index {idx}: "
                    f"expected x1 < x2 and y1 < y2, got ({x1}, {y1}, {x2}, {y2})"
                )

            if not (0.0 <= det.confidence <= 1.0):
                raise ValueError(
                    f"Confidence score at index {idx} must be in [0.0, 1.0], "
                    f"got {det.confidence}"
                )

    @staticmethod
    def _compute_iou_matrix(
        tracks: List[SingleTrack], detections: List[BoundingBox2D]
    ) -> np.ndarray:
        """Calculates pairwise Intersection-over-Union (IoU) cost matrix (1.0 - IoU)."""
        if not tracks or not detections:
            return np.empty((len(tracks), len(detections)), dtype=np.float32)

        ious = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        for t_idx, track in enumerate(tracks):
            tx1, ty1, tx2, ty2 = track.box
            track_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)

            for d_idx, det in enumerate(detections):
                dx1, dy1, dx2, dy2 = det.box
                det_area = max(0, dx2 - dx1) * max(0, dy2 - dy1)

                ix1 = max(tx1, dx1)
                iy1 = max(ty1, dy1)
                ix2 = min(tx2, dx2)
                iy2 = min(ty2, dy2)

                inter_w = max(0, ix2 - ix1)
                inter_h = max(0, iy2 - iy1)
                inter_area = inter_w * inter_h
                union = track_area + det_area - inter_area

                if union > 0:
                    ious[t_idx, d_idx] = float(inter_area) / float(union)

        return 1.0 - ious

    def _associate(
        self,
        tracks: List[SingleTrack],
        detections: List[BoundingBox2D],
        cost_limit: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Associates tracks with detections via Hungarian matching under cost limit."""
        if not tracks:
            return [], [], list(range(len(detections)))
        if not detections:
            return [], list(range(len(tracks))), []

        cost_matrix = self._compute_iou_matrix(tracks, detections)
        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        matched: List[Tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] <= cost_limit:
                matched.append((r, c))
                unmatched_tracks.discard(r)
                unmatched_dets.discard(c)

        return matched, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(self, detections: List[BoundingBox2D]) -> List[TrackedVehicle]:
        """
        Executes ByteTrack multi-stage association on input detections.

        Args:
            detections: List of valid BoundingBox2D detection items.

        Returns:
            List of confirmed TrackedVehicle objects.
        """
        self._validate_inputs(detections)
        self.frame_count += 1

        # Predict Kalman state for all existing tracks
        for track in self.tracks:
            track.predict()

        # Split detections into high-confidence and low-confidence pools
        det_high: List[BoundingBox2D] = []
        det_low: List[BoundingBox2D] = []

        for det in detections:
            if det.confidence >= self.high_thresh:
                det_high.append(det)
            elif det.confidence >= self.low_thresh:
                det_low.append(det)

        # Stage 1: Associate active tracks with high-confidence detections
        matched_1, unconfirmed_t1, unmatched_d_high = self._associate(
            self.tracks, det_high, cost_limit=self.match_thresh
        )

        for t_idx, d_idx in matched_1:
            self.tracks[t_idx].update(
                det_high[d_idx], min_confirm_hits=self.min_confirm_hits)

        # Stage 2: Associate remaining tracks with low-confidence detections
        remaining_tracks = [self.tracks[i] for i in unconfirmed_t1]
        matched_2, unconfirmed_t2, _ = self._associate(
            remaining_tracks, det_low, cost_limit=0.50
        )

        for r_idx, d_idx in matched_2:
            remaining_tracks[r_idx].update(
                det_low[d_idx], min_confirm_hits=self.min_confirm_hits)

        # Handle tracks still unmatched after both stages
        unmatched_tracks = [remaining_tracks[i] for i in unconfirmed_t2]
        for track in unmatched_tracks:
            track.mark_missed(self.max_lost_frames)

        # Initialize new tentative tracks from unmatched high-confidence detections
        for d_idx in unmatched_d_high:
            self.tracks.append(
                SingleTrack(det_high[d_idx],
                            min_confirm_hits=self.min_confirm_hits)
            )

        # Purge removed tracks
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]

        # Construct and return output payloads for confirmed tracks
        active_vehicles: List[TrackedVehicle] = []
        for track in self.tracks:
            if track.state == TrackState.CONFIRMED:
                active_vehicles.append(
                    TrackedVehicle(
                        track_id=track.track_id,
                        class_id=track.class_id,
                        class_name=track.class_name,
                        confidence=track.confidence,
                        box=track.box,
                        is_confirmed=True,
                    )
                )

        return active_vehicles
