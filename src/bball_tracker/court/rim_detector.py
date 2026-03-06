"""One-time rim/backboard localization from the first N frames."""

from __future__ import annotations

from typing import Optional

import numpy as np

from bball_tracker.detection.base import DetectorBase
from bball_tracker.detection.result import BBox


class RimDetector:
    """Averages rim detections over the first N frames to get a stable rim region."""

    def __init__(self, n_frames: int = 30) -> None:
        self._n_frames = n_frames
        self._detections: list[BBox] = []
        self.rim_region: Optional[BBox] = None

    @property
    def is_ready(self) -> bool:
        return self.rim_region is not None

    def update(self, rim: Optional[BBox]) -> None:
        """Feed a per-frame rim detection. Finalizes after n_frames."""
        if self.is_ready:
            return
        if rim is not None:
            self._detections.append(rim)
        if len(self._detections) >= self._n_frames or (
            rim is None and len(self._detections) > 0 and
            len(self._detections) + 1 >= self._n_frames
        ):
            self._finalize()

    def force_finalize(self) -> None:
        """Call after the warm-up loop to lock in the rim region."""
        if not self.is_ready and self._detections:
            self._finalize()

    def _finalize(self) -> None:
        if not self._detections:
            return
        x1 = float(np.mean([b.x1 for b in self._detections]))
        y1 = float(np.mean([b.y1 for b in self._detections]))
        x2 = float(np.mean([b.x2 for b in self._detections]))
        y2 = float(np.mean([b.y2 for b in self._detections]))
        conf = float(np.mean([b.confidence for b in self._detections]))
        self.rim_region = BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf)
