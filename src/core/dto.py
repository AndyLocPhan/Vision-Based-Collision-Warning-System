# Data Transfer Object: define data schema of modules in the system

from dataclasses import dataclass
import numpy as np
from typing import Optional, Tuple


@dataclass(frozen=True)
class StereoFramePair:
    """ StereoFramePair class: output of StereoLoader module """
    frame_id: int
    timestamp: float
    left_frame: np.ndarray
    right_frame: np.ndarray
    is_valid: bool = True


@dataclass(frozen=True)
class BoundingBox2D:
    """
    Attributes:
        class_id: Numerical class identifier (0: Car, 1: Van, 2: Truck)
        class_name: class name
        confidence: Prediction confidence score in range [0.0, 1.0]
        box: Bounding box pixel coordinates (x1, y1, x2, y2)
    """

    class_id: int
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]

    @property
    def x1(self) -> int:
        return self.box[0]

    @property
    def y1(self) -> int:
        return self.box[1]

    @property
    def x2(self) -> int:
        return self.box[2]

    @property
    def y2(self) -> int:
        return self.box[3]

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])

    @property
    def center(self) -> Tuple[float, float]:
        """Calculates (x_center, y_center) coordinate in pixel space."""
        return (self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0


@dataclass(frozen=True)
class TrackedVehicle:
    """
    Attributes:
        track_id: Persistent unique identifier for the vehicle track
        class_id: Numerical class identifier (0: Car, 1: Van, 2: Truck)
        class_name: Class name corresponding to class_id
        confidence: Associated detection confidence score in range [0.0, 1.0]
        box: Filtered bounding box pixel coordinates (x1, y1, x2, y2)
        is_confirmed: Confirmation status (True if confirmed by consecutive hits)
    """

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]
    is_confirmed: bool = True

    @property
    def x1(self) -> int:
        return self.box[0]

    @property
    def y1(self) -> int:
        return self.box[1]

    @property
    def x2(self) -> int:
        return self.box[2]

    @property
    def y2(self) -> int:
        return self.box[3]

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])

    @property
    def center(self) -> Tuple[float, float]:
        """Calculates (x_center, y_center) coordinate in pixel space."""
        return (self.box[0] + self.box[2]) / 2.0, (self.box[1] + self.box[3]) / 2.0


@dataclass(frozen=True)
class VehicleSpatialState:
    """Encapsulates estimated 3D spatial position and lane relevance for a vehicle."""

    track_id: int
    class_name: str
    box: Tuple[int, int, int, int]
    z_m: Optional[float]          # Longitudinal distance in meters
    # Lateral distance in meters (0 = ego optical axis)
    x_m: Optional[float]
    is_in_path: bool              # True if within ego-lane corridor
    is_cipv: bool                 # True if closest in-path vehicle


@dataclass(frozen=True)
class KinematicsData:
    """
    Encapsulates relative motion kinematics and collision risk metrics for a vehicle.

    Attributes:
        track_id: Tracking identifier of the evaluated vehicle (typically CIPV)
        distance_z: Current longitudinal distance in meters (Z)
        v_rel: Relative longitudinal velocity in m/s (dZ/dt; negative = closing in, positive = pulling away)
        ttc: Estimated Time-to-Collision in seconds (None if opening or stationary)
        v_rel_x: Optional relative lateral velocity in m/s (dX/dt; positive = right, negative = left)
        timestamp: Optional capture/estimation timestamp in seconds
    """

    track_id: int
    distance_z: Optional[float]
    v_rel: Optional[float]
    ttc: Optional[float]
    v_rel_x: Optional[float] = None
    timestamp: Optional[float] = None

    @property
    def is_closing(self) -> bool:
        """True if the target vehicle is actively closing in (distance decreasing)."""
        return self.v_rel is not None and self.v_rel < 0.0
