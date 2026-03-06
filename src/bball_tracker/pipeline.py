"""Pipeline: orchestrates all stages for a single video file."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from bball_tracker.config import Config
from bball_tracker.court.calibration import CourtCalibrator
from bball_tracker.court.rim_detector import RimDetector
from bball_tracker.detection.base import DetectorBase
from bball_tracker.events.ball_state import BallFSM
from bball_tracker.events.shot_classifier import ShotClassifier, ShotEvent
from bball_tracker.events.shot_detector import ShotDetector
from bball_tracker.tracking.player_id import PlayerIDManager
from bball_tracker.tracking.tracker import PlayerTracker


@dataclass
class PipelineResult:
    events: list[ShotEvent] = field(default_factory=list)
    frames_processed: int = 0


def _build_detector(cfg: Config) -> DetectorBase:
    if cfg.detector == "yolo":
        from bball_tracker.detection.yolo_backend import YOLODetector
        return YOLODetector(model_path=cfg.model_path, conf_threshold=cfg.conf_threshold)
    elif cfg.detector == "rfdetr":
        from bball_tracker.detection.rfdetr_backend import RFDETRDetector
        return RFDETRDetector(model_path=cfg.model_path, conf_threshold=cfg.conf_threshold)
    else:
        raise ValueError(f"Unknown detector: {cfg.detector}")


class Pipeline:
    """End-to-end processing pipeline."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    def run(self, video_path: Path, output_dir: Path) -> PipelineResult:
        cfg = self._cfg

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {video_path.name} | {total_frames} frames @ {fps:.1f} FPS")

        # --- Build components ---
        detector = _build_detector(cfg)
        tracker = PlayerTracker() if cfg.track_players else None
        player_id_mgr = PlayerIDManager()
        rim_detector = RimDetector(n_frames=cfg.rim_detection_frames)
        calibrator = CourtCalibrator()

        fsm = BallFSM(
            rising_min_frames=cfg.rising_min_frames,
            peak_window_frames=cfg.peak_window_frames,
            buffer_len=cfg.trajectory_buffer_frames,
        )
        shot_detector = ShotDetector(fsm=fsm)
        shot_classifier = ShotClassifier(
            make_below_px=cfg.make_below_rim_px,
            make_timeout_frames=cfg.make_timeout_frames,
            calibrator=calibrator,
            three_pt_radius_m=cfg.three_pt_radius_m,
        )

        # --- Debug video writer ---
        debug_writer: Optional[cv2.VideoWriter] = None
        if cfg.debug_video_path:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            debug_writer = cv2.VideoWriter(str(cfg.debug_video_path), fourcc, fps, (w, h))

        events: list[ShotEvent] = []
        frame_idx = 0
        first_frame: Optional[np.ndarray] = None

        # Phase 1: rim warm-up (first rim_detection_frames frames)
        print("Phase 1: Rim detection warm-up...")
        while frame_idx < cfg.rim_detection_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if first_frame is None:
                first_frame = frame.copy()
            det = detector.detect(frame)
            rim_detector.update(det.rim)
            frame_idx += 1

        rim_detector.force_finalize()

        if rim_detector.rim_region is not None:
            shot_detector.configure_rim(rim_detector.rim_region)
            shot_classifier.configure_rim(rim_detector.rim_region)
            print(f"Rim locked at Y={rim_detector.rim_region.cy:.0f}px")
        else:
            print("Warning: rim not detected in warm-up frames.")

        # Phase 2: Court calibration
        if not cfg.skip_calibration and first_frame is not None:
            print("Phase 2: Court calibration (click 4 points, press ENTER)...")
            calibrator.run_interactive(first_frame)
        else:
            print("Phase 2: Court calibration skipped (shot type will be 'unknown').")

        # Phase 3: Main processing loop
        print("Phase 3: Processing frames...")
        t0 = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_s = frame_idx / fps
            det = detector.detect(frame)

            # Tracking
            if tracker is not None and det.players:
                tracked_players_raw = tracker.update(det.players, frame)
            else:
                tracked_players_raw = det.players

            labeled_players = player_id_mgr.label_all(tracked_players_raw)

            # Shot detection
            attempt = shot_detector.update(
                frame_idx, timestamp_s, det.ball, labeled_players
            )
            if attempt is not None:
                shot_classifier.accept(attempt)
                print(f"  Shot attempt at frame {frame_idx} ({timestamp_s:.2f}s) "
                      f"by {attempt.shooter_id}")

            # Shot classification
            shot_event = shot_classifier.update(frame_idx, det.ball)
            if shot_event is not None:
                events.append(shot_event)
                print(f"  -> {shot_event.result.upper()} {shot_event.shot_type} "
                      f"by {shot_event.player_id} at {shot_event.timestamp_s:.2f}s")

            # Debug overlay
            if debug_writer is not None:
                overlay = _draw_debug(frame, det, labeled_players, rim_detector, events)
                debug_writer.write(overlay)

            frame_idx += 1

            if frame_idx % 300 == 0:
                elapsed = time.perf_counter() - t0
                fps_proc = (frame_idx - cfg.rim_detection_frames) / max(elapsed, 1e-6)
                print(f"  Frame {frame_idx}/{total_frames} | {fps_proc:.1f} fps processing")

        cap.release()
        if debug_writer:
            debug_writer.release()

        elapsed = time.perf_counter() - t0
        print(f"Done. {frame_idx} frames in {elapsed:.1f}s.")

        return PipelineResult(events=events, frames_processed=frame_idx)


def _draw_debug(
    frame: np.ndarray,
    det,
    labeled_players: dict,
    rim_detector: RimDetector,
    events: list[ShotEvent],
) -> np.ndarray:
    """Draw detection boxes and recent events on a copy of the frame."""
    out = frame.copy()

    # Player boxes
    for label, bbox in labeled_players.items():
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(out, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    # Ball box
    if det.ball is not None:
        b = det.ball
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 140, 255), 2)
        cv2.circle(out, (int(b.cx), int(b.cy)), 5, (0, 100, 255), -1)

    # Rim box
    if rim_detector.rim_region is not None:
        r = rim_detector.rim_region
        cv2.rectangle(out, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (255, 50, 50), 2)

    # Last 3 events
    for i, ev in enumerate(events[-3:]):
        text = f"{ev.result.upper()} {ev.shot_type} {ev.player_id} @{ev.timestamp_s:.1f}s"
        cv2.putText(out, text, (10, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

    return out
