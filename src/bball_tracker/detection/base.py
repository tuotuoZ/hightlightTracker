"""Abstract base class for detection backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from bball_tracker.detection.result import DetectionResult


class DetectorBase(ABC):
    """Interface that every detection backend must implement."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run inference on a single BGR frame.

        Args:
            frame: H×W×3 uint8 BGR image (OpenCV convention).

        Returns:
            DetectionResult with players, ball, and rim boxes.
        """

    def warmup(self, frame: np.ndarray) -> None:
        """Optional warm-up call (e.g. to compile TensorRT engine)."""
        self.detect(frame)
