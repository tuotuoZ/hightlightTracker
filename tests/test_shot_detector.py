"""Unit tests for ball FSM state transitions and shot detection."""

import pytest

from bball_tracker.events.ball_state import BallFSM, BallState


def _feed(fsm: BallFSM, positions: list[tuple[float, float]], start_frame: int = 0) -> BallState:
    """Feed a sequence of (cx, cy) positions and return the final FSM state."""
    state = BallState.UNKNOWN
    for i, (cx, cy) in enumerate(positions):
        state = fsm.update(start_frame + i, cx, cy)
    return state


class TestBallFSM:
    def test_starts_unknown(self) -> None:
        fsm = BallFSM()
        assert fsm.state == BallState.UNKNOWN

    def test_rising_transition(self) -> None:
        fsm = BallFSM(rising_min_frames=5)
        # Y decreasing = ball rising (image coords)
        positions = [(100.0, float(100 - i * 5)) for i in range(8)]
        state = _feed(fsm, positions)
        assert state == BallState.RISING

    def test_peak_transition_after_rising(self) -> None:
        fsm = BallFSM(rising_min_frames=5, peak_window_frames=3)
        # Rise 8 frames, then Y starts increasing
        rising = [(100.0, float(100 - i * 5)) for i in range(8)]
        falling_start = [(100.0, float(60 + i * 3)) for i in range(4)]
        state = _feed(fsm, rising + falling_start)
        assert state in (BallState.PEAK, BallState.FALLING)

    def test_full_arc(self) -> None:
        fsm = BallFSM(rising_min_frames=5, peak_window_frames=3)
        rising = [(100.0, float(100 - i * 5)) for i in range(10)]  # peak ~50
        falling = [(100.0, float(50 + i * 5)) for i in range(10)]  # back down
        state = _feed(fsm, rising + falling)
        assert state == BallState.FALLING

    def test_gap_resets_rising(self) -> None:
        fsm = BallFSM(rising_min_frames=5)
        # Some rising frames
        rising = [(100.0, float(100 - i * 5)) for i in range(6)]
        _feed(fsm, rising)
        assert fsm.state == BallState.RISING
        # Gap (ball not detected)
        fsm.update(100, None, None)
        assert fsm.state == BallState.UNKNOWN

    def test_reset(self) -> None:
        fsm = BallFSM(rising_min_frames=5)
        rising = [(100.0, float(100 - i * 5)) for i in range(8)]
        _feed(fsm, rising)
        fsm.reset()
        assert fsm.state == BallState.UNKNOWN
        assert len(fsm.buffer) == 0

    def test_no_false_rising_on_flat_trajectory(self) -> None:
        fsm = BallFSM(rising_min_frames=5)
        flat = [(100.0, 100.0) for _ in range(10)]
        state = _feed(fsm, flat)
        assert state == BallState.UNKNOWN

    def test_buffer_max_len(self) -> None:
        fsm = BallFSM(rising_min_frames=5, buffer_len=10)
        for i in range(20):
            fsm.update(i, 100.0, float(100 - i))
        assert len(fsm.buffer) <= 10
