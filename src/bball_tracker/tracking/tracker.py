"""ByteTrack player tracker via BoxMOT."""

from __future__ import annotations

from typing import Optional

import numpy as np

from bball_tracker.detection.result import BBox


class PlayerTracker:
    """Wraps BoxMOT ByteTrack to assign stable track IDs to player bboxes."""

    def __init__(self, device: str = "cuda") -> None:
        try:
            from boxmot import ByteTrack  # type: ignore[import]
        except ImportError as exc:
            raise ImportError("boxmot is not installed. Run: pip install boxmot") from exc

        self._tracker = ByteTrack()
        self._device = device

    def update(self, players: list[BBox], frame: np.ndarray) -> list[BBox]:
        """Update tracker with new detections, return bboxes with track_id set.

        Args:
            players: Raw detection bboxes (track_id=-1).
            frame:   Current BGR frame (required by some BoxMOT trackers).

        Returns:
            List of BBox with track_id assigned by ByteTrack.
        """
        if not players:
            # Feed empty array to keep tracker state consistent
            dets = np.empty((0, 6), dtype=np.float32)
        else:
            # BoxMOT expects: [x1, y1, x2, y2, conf, cls]
            dets = np.array(
                [[p.x1, p.y1, p.x2, p.y2, p.confidence, 0] for p in players],
                dtype=np.float32,
            )

        tracks = self._tracker.update(dets, frame)  # (N, 7): x1,y1,x2,y2,id,conf,cls

        result: list[BBox] = []
        for t in tracks:
            x1, y1, x2, y2, tid, conf, _ = t
            result.append(BBox(
                x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                confidence=float(conf), track_id=int(tid),
            ))
        return result
