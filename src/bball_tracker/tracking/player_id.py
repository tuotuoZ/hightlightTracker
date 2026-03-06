"""Stable Player1..N labeling from numeric ByteTrack IDs."""

from __future__ import annotations

from bball_tracker.detection.result import BBox


class PlayerIDManager:
    """Maps volatile ByteTrack integer IDs to stable 'Player1', 'Player2', ... labels."""

    def __init__(self) -> None:
        self._id_to_label: dict[int, str] = {}
        self._next_index: int = 1

    def label(self, track_id: int) -> str:
        """Return the stable label for a given ByteTrack ID."""
        if track_id not in self._id_to_label:
            self._id_to_label[track_id] = f"Player{self._next_index}"
            self._next_index += 1
        return self._id_to_label[track_id]

    def label_all(self, players: list[BBox]) -> dict[str, BBox]:
        """Return {label: bbox} mapping for a list of tracked player bboxes."""
        return {self.label(p.track_id): p for p in players if p.track_id >= 0}

    def rename(self, old_label: str, new_label: str) -> None:
        """Rename a player label (e.g. 'Player2' -> 'John')."""
        for tid, lbl in self._id_to_label.items():
            if lbl == old_label:
                self._id_to_label[tid] = new_label
                return
        raise KeyError(f"No player with label '{old_label}'")

    @property
    def all_labels(self) -> dict[int, str]:
        return dict(self._id_to_label)
