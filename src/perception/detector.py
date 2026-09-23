from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
import numpy as np
import torch
from ultralytics import YOLO

from src.core.dto import BoundingBox2D


class IVehicleDetector(ABC):
    """Abstract interface defining the contract for vehicle detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[BoundingBox2D]:
        """
        Args:
            frame: Preprocessed image frame (H x W x C) in RGB format

        Returns:
            List of BoundingBox2D objects containing detected vehicles.
        """
        pass


class YOLOVehicleDetector(IVehicleDetector):
    """YOLO implementation conforming to IVehicleDetector"""

    TARGET_CLASSES = {0: "Car", 1: "Van", 2: "Truck"}

    def __init__(
        self,
        weights_path: str,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.50,
        device: str = "auto",
    ):
        model_file = Path(weights_path)
        if not model_file.is_file():
            raise FileNotFoundError(
                f"Model weights file not found: {model_file.resolve()}"
            )

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda:0"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.model = YOLO(str(model_file))
        self.model.to(self.device)

    def detect(self, frame: np.ndarray) -> List[BoundingBox2D]:
        """
        Executes inference on a single frame for vehicle classes

        Args:
            frame: Preprocessed image of shape (192, 640, 3) in RGB format

        Returns:
            List of BoundingBox2D objects with detected vehicle coordinates.
        """
        # Defensive input dimension and type validation
        # Strict input validation: must be ndarray and strictly (192, 640, 3)
        if not isinstance(frame, np.ndarray):
            raise TypeError(
                f"Input frame must be a numpy ndarray, got {type(frame).__name__}"
            )
        if frame.shape != (192, 640, 3):
            raise ValueError(
                f"Input frame dimension mismatch: expected shape (192, 640, 3), got {frame.shape}"
            )

        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[BoundingBox2D] = []
        if not results:
            return detections

        first_result = results[0]
        boxes = first_result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in self.TARGET_CLASSES:
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1, x2, y2 = int(xyxy[0]), int(
                    xyxy[1]), int(xyxy[2]), int(xyxy[3])

                detections.append(
                    BoundingBox2D(
                        class_id=cls_id,
                        class_name=self.TARGET_CLASSES[cls_id],
                        confidence=conf,
                        box=(x1, y1, x2, y2),
                    )
                )

        return detections
