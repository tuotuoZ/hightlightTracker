"""Unit tests for detection result dataclasses."""

import numpy as np
import pytest

from bball_tracker.detection.result import BBox, DetectionResult


class TestBBox:
    def test_center(self) -> None:
        b = BBox(0, 0, 100, 80)
        assert b.cx == pytest.approx(50.0)
        assert b.cy == pytest.approx(40.0)

    def test_width_height(self) -> None:
        b = BBox(10, 20, 60, 70)
        assert b.width == pytest.approx(50.0)
        assert b.height == pytest.approx(50.0)

    def test_feet_pt(self) -> None:
        b = BBox(10, 20, 110, 120)
        fx, fy = b.feet_pt
        assert fx == pytest.approx(60.0)   # cx
        assert fy == pytest.approx(120.0)  # y2

    def test_iou_full_overlap(self) -> None:
        b = BBox(0, 0, 10, 10)
        assert b.iou(b) == pytest.approx(1.0)

    def test_iou_no_overlap(self) -> None:
        a = BBox(0, 0, 10, 10)
        b = BBox(20, 20, 30, 30)
        assert a.iou(b) == pytest.approx(0.0)

    def test_iou_partial(self) -> None:
        a = BBox(0, 0, 10, 10)
        b = BBox(5, 0, 15, 10)
        # Intersection: 5×10=50, union: 100+100-50=150
        assert a.iou(b) == pytest.approx(50 / 150)

    def test_as_xyxy(self) -> None:
        b = BBox(1, 2, 3, 4)
        arr = b.as_xyxy()
        assert arr.dtype == np.float32
        np.testing.assert_array_equal(arr, [1, 2, 3, 4])


class TestDetectionResult:
    def test_defaults(self) -> None:
        d = DetectionResult()
        assert d.players == []
        assert d.ball is None
        assert d.rim is None

    def test_with_data(self) -> None:
        ball = BBox(40, 40, 60, 60, confidence=0.9)
        rim = BBox(100, 200, 150, 220, confidence=0.8)
        players = [BBox(0, 0, 50, 200), BBox(300, 0, 350, 200)]
        d = DetectionResult(players=players, ball=ball, rim=rim)
        assert len(d.players) == 2
        assert d.ball is ball
        assert d.rim is rim
