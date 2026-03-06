"""RF-DETR detection backend (Apache-2.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from bball_tracker.detection.base import DetectorBase
from bball_tracker.detection.result import BBox, DetectionResult

_CLASS_PERSON = "person"
_CLASS_BALL = "ball"
_CLASS_RIM = "rim"


class RFDETRDetector(DetectorBase):
    """Wraps Roboflow RF-DETR for player / ball / rim detection.

    Requires: pip install rfdetr
    Fine-tuned weights are required for basketball classes.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.35,
        device: str = "cuda",
    ) -> None:
        try:
            from rfdetr import RFDETRBase  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "rfdetr is not installed. Run: pip install rfdetr"
            ) from exc

        kwargs: dict = {"device": device}
        if model_path:
            kwargs["pretrain_weights"] = str(model_path)

        self._model = RFDETRBase(**kwargs)
        self._conf = conf_threshold

    def detect(self, frame: np.ndarray) -> DetectionResult:
        import cv2  # type: ignore[import]

        # RF-DETR expects RGB PIL image or numpy array
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = self._model.predict(rgb, threshold=self._conf)

        players: list[BBox] = []
        ball: Optional[BBox] = None
        rim: Optional[BBox] = None

        # detections.xyxy: (N,4), detections.confidence: (N,), detections.class_id: (N,)
        for i in range(len(detections.xyxy)):
            x1, y1, x2, y2 = detections.xyxy[i]
            conf = float(detections.confidence[i])
            cls_name = detections.data.get("class_name", [""])[i] if hasattr(detections, "data") else ""

            bbox = BBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), confidence=conf)

            if cls_name == _CLASS_PERSON:
                players.append(bbox)
            elif cls_name == _CLASS_BALL:
                if ball is None or conf > ball.confidence:
                    ball = bbox
            elif cls_name == _CLASS_RIM:
                if rim is None or conf > rim.confidence:
                    rim = bbox

        return DetectionResult(players=players, ball=ball, rim=rim)
