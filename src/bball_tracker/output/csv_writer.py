"""Write shot events to CSV."""

from __future__ import annotations

import csv
from pathlib import Path

from bball_tracker.events.shot_classifier import ShotEvent


_FIELDS = ["timestamp", "player", "shot_type", "result", "frame_idx"]


def write_csv(events: list[ShotEvent], path: Path) -> None:
    """Write events to a CSV file with headers."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        for ev in events:
            writer.writerow({
                "timestamp": f"{ev.timestamp_s:.3f}",
                "player": ev.player_id or "unknown",
                "shot_type": ev.shot_type,
                "result": ev.result,
                "frame_idx": ev.frame_idx,
            })
