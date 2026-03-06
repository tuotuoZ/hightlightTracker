"""Detection backends."""

from bball_tracker.detection.base import DetectorBase
from bball_tracker.detection.result import BBox, DetectionResult

__all__ = ["DetectorBase", "BBox", "DetectionResult"]
