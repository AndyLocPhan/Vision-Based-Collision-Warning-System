# Data Transfer Object: define data schema of modules in the system

from dataclasses import dataclass
from typing import Optional
import numpy as np

# StereoFramePair class: output of StereoLoader module


@dataclass(frozen=True)
class StereoFramePair:
    frame_id: int
    timestamp: float
    left_frame: np.ndarray
    right_frame: np.ndarray
    is_valid: bool = True
