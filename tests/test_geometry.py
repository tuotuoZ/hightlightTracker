"""Unit tests for court geometry (3PT classification)."""

import pytest

from bball_tracker.court.geometry import classify_shot_type, distance_to_basket_m, is_three_point

NBA_ARC = 7.24
FIBA_ARC = 6.75


class TestDistanceToBasket:
    def test_at_basket(self) -> None:
        assert distance_to_basket_m(0.0, 0.0) == pytest.approx(0.0)

    def test_known_distance(self) -> None:
        # 3-4-5 right triangle
        assert distance_to_basket_m(3.0, 4.0) == pytest.approx(5.0)


class TestIsThreePoint:
    def test_paint_is_two(self) -> None:
        assert not is_three_point(0.0, 2.0, NBA_ARC)

    def test_just_inside_arc_is_two(self) -> None:
        assert not is_three_point(0.0, 7.0, NBA_ARC)

    def test_just_outside_arc_is_three(self) -> None:
        assert is_three_point(0.0, 7.5, NBA_ARC)

    def test_corner_three_nba(self) -> None:
        # Corner 3: far from basket along x
        assert is_three_point(7.5, 1.0, NBA_ARC)

    def test_fiba_arc_smaller(self) -> None:
        # 6.8m is 3PT under FIBA but 2PT under NBA
        assert is_three_point(0.0, 6.8, FIBA_ARC)
        assert not is_three_point(0.0, 6.8, NBA_ARC)


class TestClassifyShotType:
    def test_two_point(self) -> None:
        assert classify_shot_type(0.0, 3.0, NBA_ARC) == "2PT"

    def test_three_point(self) -> None:
        assert classify_shot_type(0.0, 8.0, NBA_ARC) == "3PT"
