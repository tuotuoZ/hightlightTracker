"""Court homography calibration: image pixels -> court coordinates (meters)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# Default NBA half-court reference points in meters (origin = center of basket).
# Points: left corner, right corner, top-left 3PT wing, top-right 3PT wing.
NBA_COURT_PTS_M = np.array([
    [-7.5, 0.0],   # left baseline corner
    [ 7.5, 0.0],   # right baseline corner
    [-7.5, 14.0],  # left half-court corner
    [ 7.5, 14.0],  # right half-court corner
], dtype=np.float32)


class CourtCalibrator:
    """Computes homography H from 4+ image points to court coordinates.

    Usage:
        cal = CourtCalibrator()
        cal.run_interactive(first_frame)  # opens OpenCV window for clicking
        court_pt = cal.to_court(pixel_x, pixel_y)
    """

    def __init__(self) -> None:
        self._H: Optional[np.ndarray] = None

    @property
    def is_calibrated(self) -> bool:
        return self._H is not None

    def calibrate_from_points(
        self,
        image_pts: np.ndarray,
        court_pts: Optional[np.ndarray] = None,
    ) -> None:
        """Compute H from corresponding image <-> court point pairs.

        Args:
            image_pts: (N,2) float32 pixel coordinates.
            court_pts: (N,2) float32 court coordinates in meters.
                       Defaults to NBA_COURT_PTS_M when N==4.
        """
        if court_pts is None:
            court_pts = NBA_COURT_PTS_M

        assert image_pts.shape[0] >= 4, "Need at least 4 point pairs."
        H, _ = cv2.findHomography(image_pts.astype(np.float32), court_pts)
        if H is None:
            raise RuntimeError("findHomography failed — check your point correspondences.")
        self._H = H

    def run_interactive(self, frame: np.ndarray) -> None:
        """Open a window and let the user click 4 court reference points.

        Instructions are drawn on the frame. Points must be clicked in order:
          1. Left baseline corner
          2. Right baseline corner
          3. Left half-court corner
          4. Right half-court corner
        """
        clicked: list[tuple[int, int]] = []
        labels = [
            "1: Left baseline corner",
            "2: Right baseline corner",
            "3: Left half-court corner",
            "4: Right half-court corner",
        ]
        display = frame.copy()

        def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
            if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
                clicked.append((x, y))
                cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
                cv2.putText(display, str(len(clicked)), (x + 8, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Court Calibration", display)

        cv2.namedWindow("Court Calibration", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Court Calibration", _on_mouse)

        # Draw instructions
        for i, lbl in enumerate(labels):
            cv2.putText(display, lbl, (10, 30 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
        cv2.putText(display, "Press ENTER when done (ESC to skip)",
                    (10, 30 + len(labels) * 28 + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

        cv2.imshow("Court Calibration", display)

        while True:
            key = cv2.waitKey(20)
            if key == 13 and len(clicked) >= 4:  # ENTER
                break
            if key == 27:  # ESC
                print("Calibration skipped.")
                cv2.destroyWindow("Court Calibration")
                return

        cv2.destroyWindow("Court Calibration")

        image_pts = np.array(clicked[:4], dtype=np.float32)
        self.calibrate_from_points(image_pts)
        print("Court calibration complete.")

    def to_court(self, px: float, py: float) -> tuple[float, float]:
        """Project a single pixel point to court coordinates (meters)."""
        if self._H is None:
            raise RuntimeError("Calibrator not yet calibrated.")
        pt = np.array([[[px, py]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._H)
        return float(out[0, 0, 0]), float(out[0, 0, 1])

    def save(self, path: Path) -> None:
        if self._H is None:
            raise RuntimeError("Nothing to save — not calibrated.")
        np.save(str(path), self._H)

    def load(self, path: Path) -> None:
        self._H = np.load(str(path))
