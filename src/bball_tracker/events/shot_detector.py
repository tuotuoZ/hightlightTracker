"""Shot attempt trigger logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from bball_tracker.detection.result import BBox
from bball_tracker.events.ball_state import BallFSM, BallPoint, BallState


@dataclass
class ShotAttempt:
    """A detected shot attempt, pending make/miss classification."""

    frame_idx: int          # frame when FALLING was confirmed
    timestamp_s: float
    shooter_id: Optional[str]
    shooter_bbox: Optional[BBox]
    trajectory: list[BallPoint]
    apex_y: float           # lowest image-Y (highest point) of arc
    apex_cx: float          # ball X at apex


class ShotDetector:
    """Watches the ball FSM and emits ShotAttempt events.

    A shot attempt is logged when:
      - FSM transitions through RISING → PEAK → FALLING
      - The apex is above the rim Y threshold
      - The apex X is within the horizontal rim region
    """

    def __init__(
        self,
        fsm: BallFSM,
        rim_y_threshold_px: float = 0.0,  # apex must be above (less than) this Y
        rim_x_min: float = 0.0,
        rim_x_max: float = 9999.0,
        rim_x_slack: float = 1.5,  # multiplier for rim width tolerance
    ) -> None:
        self._fsm = fsm
        self._rim_y = rim_y_threshold_px
        self._rim_x_min = rim_x_min
        self._rim_x_max = rim_x_max
        self._rim_x_slack = rim_x_slack

    def configure_rim(self, rim: BBox) -> None:
        """Update rim geometry used for trajectory validation."""
        self._rim_y = rim.cy
        half_w = rim.width * self._rim_x_slack / 2.0
        self._rim_x_min = rim.cx - half_w
        self._rim_x_max = rim.cx + half_w

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        ball_bbox: Optional[BBox],
        tracked_players: dict[str, BBox],
    ) -> Optional[ShotAttempt]:
        """Feed per-frame state. Returns ShotAttempt when one is detected."""
        ball_cx = ball_bbox.cx if ball_bbox else None
        ball_cy = ball_bbox.cy if ball_bbox else None

        prev_state = self._fsm.state
        new_state = self._fsm.update(frame_idx, ball_cx, ball_cy)

        if prev_state != BallState.FALLING and new_state == BallState.FALLING:
            attempt = self._build_attempt(frame_idx, timestamp_s, tracked_players)
            if attempt is not None:
                self._fsm.reset()
                return attempt
        return None

    def _build_attempt(
        self,
        frame_idx: int,
        timestamp_s: float,
        tracked_players: dict[str, BBox],
    ) -> Optional[ShotAttempt]:
        trajectory = list(self._fsm.buffer)
        if not trajectory:
            return None

        # Find apex = point with minimum Y (highest on screen)
        apex = min(trajectory, key=lambda p: p.cy)

        # Validate: apex above rim
        if apex.cy >= self._rim_y:
            return None

        # Validate: apex X within extended rim region
        if not (self._rim_x_min <= apex.cx <= self._rim_x_max):
            return None

        # Nearest player to ball at rising onset
        shooter_id, shooter_bbox = self._nearest_player(apex, tracked_players)

        return ShotAttempt(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            shooter_id=shooter_id,
            shooter_bbox=shooter_bbox,
            trajectory=trajectory,
            apex_y=apex.cy,
            apex_cx=apex.cx,
        )

    @staticmethod
    def _nearest_player(
        apex: BallPoint,
        players: dict[str, BBox],
    ) -> tuple[Optional[str], Optional[BBox]]:
        if not players:
            return None, None
        best_id = min(players, key=lambda pid: (
            (players[pid].cx - apex.cx) ** 2 + (players[pid].cy - apex.cy) ** 2
        ))
        return best_id, players[best_id]
