# Data Transfer Object: define data schema of modules in the system

from dataclasses import dataclass
import numpy as np

# StereoFramePair class: output of StereoLoader module


@dataclass(frozen=True)
class StereoFramePair:
    frame_id: int
    timestamp: float
    left_frame: np.ndarray
    right_frame: np.ndarray
    is_valid: bool = True
