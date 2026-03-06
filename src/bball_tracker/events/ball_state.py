"""Ball trajectory buffer and FSM (UNKNOWN → RISING → PEAK → FALLING → EVALUATED)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class BallState(Enum):
    UNKNOWN = auto()
    RISING = auto()   # Y decreasing (image coords: 0 top)
    PEAK = auto()
    FALLING = auto()
    EVALUATED = auto()


@dataclass
class BallPoint:
    frame_idx: int
    cx: float
    cy: float  # image Y — smaller = higher on screen


@dataclass
class TrajectoryBuffer:
    """Sliding window of recent ball positions."""

    max_len: int = 60
    _buf: deque[BallPoint] = field(default_factory=deque)

    def push(self, frame_idx: int, cx: float, cy: float) -> None:
        self._buf.append(BallPoint(frame_idx=frame_idx, cx=cx, cy=cy))
        while len(self._buf) > self.max_len:
            self._buf.popleft()

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self):  # type: ignore[override]
        return iter(self._buf)

    def last(self, n: int) -> list[BallPoint]:
        pts = list(self._buf)
        return pts[-n:] if n <= len(pts) else pts

    def since_frame(self, frame_idx: int) -> list[BallPoint]:
        return [p for p in self._buf if p.frame_idx >= frame_idx]


class BallFSM:
    """Finite-state machine that transitions through UNKNOWN → RISING → PEAK → FALLING.

    Consumed by ShotDetector to detect shot arc events.
    """

    def __init__(
        self,
        rising_min_frames: int = 5,
        peak_window_frames: int = 3,
        buffer_len: int = 60,
    ) -> None:
        self._rising_min = rising_min_frames
        self._peak_window = peak_window_frames
        self.buffer = TrajectoryBuffer(max_len=buffer_len)
        self.state = BallState.UNKNOWN
        self._rising_start_frame: Optional[int] = None

    def update(self, frame_idx: int, ball_cx: Optional[float], ball_cy: Optional[float]) -> BallState:
        """Feed the current frame's ball position (or None if not detected)."""
        if ball_cx is None or ball_cy is None:
            # Gap in detection — reset FSM to avoid phantom shots
            if self.state in (BallState.RISING, BallState.PEAK):
                self.state = BallState.UNKNOWN
            return self.state

        self.buffer.push(frame_idx, ball_cx, ball_cy)

        if self.state == BallState.UNKNOWN:
            self._try_transition_rising()
        elif self.state == BallState.RISING:
            self._try_transition_peak(frame_idx)
        elif self.state == BallState.PEAK:
            self._try_transition_falling()
        elif self.state == BallState.FALLING:
            pass  # Caller resets to UNKNOWN after evaluation
        elif self.state == BallState.EVALUATED:
            pass

        return self.state

    def reset(self) -> None:
        self.state = BallState.UNKNOWN
        self._rising_start_frame = None
        self.buffer.clear()

    def _try_transition_rising(self) -> None:
        recent = self.buffer.last(self._rising_min + 1)
        if len(recent) < self._rising_min:
            return
        # Rising = Y values consistently decreasing (ball moving up on screen)
        ys = [p.cy for p in recent[-self._rising_min:]]
        if all(ys[i] > ys[i + 1] for i in range(len(ys) - 1)):
            self.state = BallState.RISING
            self._rising_start_frame = recent[-self._rising_min].frame_idx

    def _try_transition_peak(self, frame_idx: int) -> None:
        recent = self.buffer.last(self._peak_window + 1)
        if len(recent) < self._peak_window + 1:
            return
        # Rising frames so far
        rising_pts = self.buffer.since_frame(self._rising_start_frame or 0)
        if len(rising_pts) < self._rising_min:
            return
        # Peak detected when Y starts increasing after rising
        last_ys = [p.cy for p in recent[-(self._peak_window + 1):]]
        if last_ys[-1] > last_ys[-2]:  # Y increased — past peak
            self.state = BallState.PEAK

    def _try_transition_falling(self) -> None:
        recent = self.buffer.last(3)
        if len(recent) < 2:
            return
        ys = [p.cy for p in recent]
        if all(ys[i] < ys[i + 1] for i in range(len(ys) - 1)):
            self.state = BallState.FALLING

    @property
    def rising_start_frame(self) -> Optional[int]:
        return self._rising_start_frame
