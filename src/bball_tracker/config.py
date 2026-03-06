"""Pydantic config model for the pipeline."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class League(str, Enum):
    NBA = "nba"
    FIBA = "fiba"


THREE_PT_RADIUS_M: dict[League, float] = {
    League.NBA: 7.24,
    League.FIBA: 6.75,
}


class Config(BaseModel):
    # Detection
    detector: str = "yolo"
    model_path: Optional[Path] = None
    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    # Classification
    league: League = League.NBA

    # Tracking
    track_players: bool = True

    # Court calibration
    skip_calibration: bool = False

    # Rim detection: number of frames to average over
    rim_detection_frames: int = 30

    # Ball trajectory FSM
    trajectory_buffer_frames: int = 60
    rising_min_frames: int = 5
    peak_window_frames: int = 3

    # Shot classifier
    make_below_rim_px: int = 30  # ball must travel this far below rim Y
    make_timeout_frames: int = 45

    # Output / debug
    debug_video_path: Optional[Path] = None

    @property
    def three_pt_radius_m(self) -> float:
        return THREE_PT_RADIUS_M[self.league]
