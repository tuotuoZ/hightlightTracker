"""Make/miss + 2PT/3PT shot classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from bball_tracker.court.calibration import CourtCalibrator
from bball_tracker.court.geometry import classify_shot_type
from bball_tracker.detection.result import BBox
from bball_tracker.events.shot_detector import ShotAttempt


@dataclass
class ShotEvent:
    """Fully classified shot event written to output."""

    frame_idx: int
    timestamp_s: float
    player_id: Optional[str]
    shot_type: str          # '2PT' | '3PT' | 'unknown'
    result: str             # 'make' | 'miss'
    shooter_bbox: Optional[BBox]
    ball_trajectory_pts: list[tuple[float, float]]  # (cx, cy) pairs


class ShotClassifier:
    """Classifies pending ShotAttempts into ShotEvents.

    Make detection:
      - Watch ball Y in subsequent frames after the attempt.
      - MAKE: ball crosses rim_y AND continues at least make_below_px further down
              within make_timeout_frames.
      - MISS: timeout expires without MAKE conditions.

    2PT/3PT:
      - Projects shooter's feet through homography to court coords.
      - Falls back to 'unknown' if calibration is unavailable.
    """

    def __init__(
        self,
        rim_y: float = 0.0,
        make_below_px: int = 30,
        make_timeout_frames: int = 45,
        calibrator: Optional[CourtCalibrator] = None,
        three_pt_radius_m: float = 7.24,
    ) -> None:
        self._rim_y = rim_y
        self._make_below_px = make_below_px
        self._make_timeout = make_timeout_frames
        self._calibrator = calibrator
        self._three_pt_radius = three_pt_radius_m

        self._pending: Optional[ShotAttempt] = None
        self._pending_since: int = 0
        self._seen_below_rim: bool = False

    def configure_rim(self, rim: BBox) -> None:
        self._rim_y = rim.cy

    def accept(self, attempt: ShotAttempt) -> None:
        """Register a new ShotAttempt for make/miss evaluation."""
        self._pending = attempt
        self._pending_since = attempt.frame_idx
        self._seen_below_rim = False

    def update(
        self,
        frame_idx: int,
        ball_bbox: Optional[BBox],
    ) -> Optional[ShotEvent]:
        """Feed per-frame ball position. Returns ShotEvent when classified."""
        if self._pending is None:
            return None

        elapsed = frame_idx - self._pending_since

        if ball_bbox is not None:
            ball_cy = ball_bbox.cy
            if ball_cy > self._rim_y:
                self._seen_below_rim = True
            if self._seen_below_rim and ball_cy > self._rim_y + self._make_below_px:
                return self._emit("make", frame_idx)

        if elapsed >= self._make_timeout:
            return self._emit("miss", frame_idx)

        return None

    def _emit(self, result: str, frame_idx: int) -> ShotEvent:
        attempt = self._pending
        assert attempt is not None
        self._pending = None

        shot_type = self._classify_shot_type(attempt)
        traj = [(p.cx, p.cy) for p in attempt.trajectory]

        return ShotEvent(
            frame_idx=attempt.frame_idx,
            timestamp_s=attempt.timestamp_s,
            player_id=attempt.shooter_id,
            shot_type=shot_type,
            result=result,
            shooter_bbox=attempt.shooter_bbox,
            ball_trajectory_pts=traj,
        )

    def _classify_shot_type(self, attempt: ShotAttempt) -> str:
        if attempt.shooter_bbox is None:
            return "unknown"
        if self._calibrator is None or not self._calibrator.is_calibrated:
            return "unknown"
        fx, fy = attempt.shooter_bbox.feet_pt
        try:
            cx, cy = self._calibrator.to_court(fx, fy)
        except Exception:
            return "unknown"
        return classify_shot_type(cx, cy, self._three_pt_radius)
