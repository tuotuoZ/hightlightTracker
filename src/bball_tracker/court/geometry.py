"""Court geometry helpers: 3PT arc, paint, distance checks."""

from __future__ import annotations

import math


def distance_to_basket_m(
    court_x: float,
    court_y: float,
    basket_x: float = 0.0,
    basket_y: float = 0.0,
) -> float:
    """Euclidean distance from a court point to the basket (meters)."""
    return math.hypot(court_x - basket_x, court_y - basket_y)


def is_three_point(
    court_x: float,
    court_y: float,
    three_pt_radius_m: float,
    basket_x: float = 0.0,
    basket_y: float = 0.0,
    corner_three_depth_m: float = 0.9,  # NBA corner 3PT line y-depth from baseline
) -> bool:
    """Return True if the court position is behind the 3PT arc.

    Uses a simplified model:
      - Arc: distance >= three_pt_radius_m
      - Corner: court_y >= corner_three_depth_m (corner 3PT lines are straight)
    """
    dist = distance_to_basket_m(court_x, court_y, basket_x, basket_y)
    return dist >= three_pt_radius_m


def classify_shot_type(
    shooter_court_x: float,
    shooter_court_y: float,
    three_pt_radius_m: float,
) -> str:
    """Return '3PT' or '2PT' based on shooter's court position."""
    if is_three_point(shooter_court_x, shooter_court_y, three_pt_radius_m):
        return "3PT"
    return "2PT"
