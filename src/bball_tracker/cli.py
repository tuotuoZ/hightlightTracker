"""CLI entry point: bball-tracker process-video."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click

from bball_tracker.config import Config, League
from bball_tracker.pipeline import Pipeline


@click.group()
def main() -> None:
    """Basketball shot statistics tracker."""


@main.command("process-video")
@click.argument("video_path", type=click.Path(exists=True, path_type=Path))
@click.option("--output-dir", "-o", type=click.Path(path_type=Path), default=Path("outputs"),
              show_default=True, help="Directory for CSV/JSON output.")
@click.option("--detector", type=click.Choice(["yolo", "rfdetr"]), default="yolo",
              show_default=True, help="Detection backend.")
@click.option("--model-path", type=click.Path(path_type=Path), default=None,
              help="Path to custom weights. Defaults to bundled/downloaded weights.")
@click.option("--league", type=click.Choice(["nba", "fiba"]), default="nba",
              show_default=True, help="3PT arc distance (NBA 7.24 m / FIBA 6.75 m).")
@click.option("--conf-threshold", type=float, default=0.35, show_default=True,
              help="Detection confidence threshold.")
@click.option("--debug-video", type=click.Path(path_type=Path), default=None,
              help="Write debug overlay video to this path.")
@click.option("--skip-calibration", is_flag=True, default=False,
              help="Skip court calibration (disables 2PT/3PT classification).")
def process_video(
    video_path: Path,
    output_dir: Path,
    detector: str,
    model_path: Optional[Path],
    league: str,
    conf_threshold: float,
    debug_video: Optional[Path],
    skip_calibration: bool,
) -> None:
    """Process VIDEO_PATH and output shot statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config(
        detector=detector,
        model_path=model_path,
        league=League(league),
        conf_threshold=conf_threshold,
        debug_video_path=debug_video,
        skip_calibration=skip_calibration,
    )

    pipeline = Pipeline(cfg)
    try:
        result = pipeline.run(video_path, output_dir)
    except KeyboardInterrupt:
        click.echo("\nInterrupted.", err=True)
        sys.exit(1)

    stem = video_path.stem
    csv_path = output_dir / f"{stem}_shots.csv"
    json_path = output_dir / f"{stem}_shots.json"

    from bball_tracker.output.csv_writer import write_csv
    from bball_tracker.output.json_writer import write_json

    write_csv(result.events, csv_path)
    write_json(result.events, json_path)

    click.echo(f"Processed {result.frames_processed} frames.")
    click.echo(f"Detected {len(result.events)} shot events.")
    click.echo(f"CSV  -> {csv_path}")
    click.echo(f"JSON -> {json_path}")
