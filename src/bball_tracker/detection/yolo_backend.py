"""YOLOv8/v11 detection backend via Ultralytics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from bball_tracker.detection.base import DetectorBase
from bball_tracker.detection.result import BBox, DetectionResult

# COCO class indices for the pre-trained model
_COCO_PERSON = 0
_COCO_SPORTS_BALL = 32

# Class names expected from a basketball fine-tuned model
_CLASS_PERSON = "person"
_CLASS_BALL = "ball"
_CLASS_RIM = "rim"


class YOLODetector(DetectorBase):
    """Wraps Ultralytics YOLO for player / ball / rim detection.

    With a pre-trained COCO model, detects 'person' and 'sports ball'.
    After fine-tuning on basketball data, also detects 'rim'.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.35,
        device: str = "cuda",
    ) -> None:
        from ultralytics import YOLO  # type: ignore[import]

        weights = str(model_path) if model_path else "yolov8m.pt"
        self._model = YOLO(weights)
        self._conf = conf_threshold
        self._device = device
        self._names: dict[int, str] = {}

    def detect(self, frame: np.ndarray) -> DetectionResult:
        results = self._model.predict(
            frame,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )
        if not results:
            return DetectionResult()

        r = results[0]
        if not self._names:
            self._names = r.names  # type: ignore[assignment]

        players: list[BBox] = []
        ball: Optional[BBox] = None
        rim: Optional[BBox] = None

        boxes = r.boxes
        if boxes is None:
            return DetectionResult()

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf)

            cls_name = self._names.get(cls_id, "")

            if cls_name == _CLASS_PERSON or cls_id == _COCO_PERSON:
                players.append(bbox)
            elif cls_name == _CLASS_BALL or cls_id == _COCO_SPORTS_BALL:
                # Keep only the highest-confidence ball detection
                if ball is None or conf > ball.confidence:
                    ball = bbox
            elif cls_name == _CLASS_RIM:
                if rim is None or conf > rim.confidence:
                    rim = bbox

        return DetectionResult(players=players, ball=ball, rim=rim)
