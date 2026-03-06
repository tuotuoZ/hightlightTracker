"""Write shot events to JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bball_tracker.events.shot_classifier import ShotEvent


def _event_to_dict(ev: ShotEvent) -> dict[str, Any]:
    shooter_bbox = None
    if ev.shooter_bbox is not None:
        b = ev.shooter_bbox
        shooter_bbox = {"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2}

    return {
        "frame_idx": ev.frame_idx,
        "timestamp_s": round(ev.timestamp_s, 3),
        "player_id": ev.player_id,
        "shot_type": ev.shot_type,
        "result": ev.result,
        "shooter_bbox": shooter_bbox,
        "ball_trajectory_pts": [
            {"cx": round(cx, 1), "cy": round(cy, 1)}
            for cx, cy in ev.ball_trajectory_pts
        ],
    }


def write_json(events: list[ShotEvent], path: Path) -> None:
    """Write events to a JSON file."""
    data = [_event_to_dict(ev) for ev in events]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
