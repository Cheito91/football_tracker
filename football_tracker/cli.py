"""
Command-line interface for football-tracker.

Sub-commands
------------
run     Execute the full radar pipeline on a video file.
export  Convert a PyTorch model to ONNX.

Usage examples
--------------
::

    football-tracker run \\
        --source data/videos/match.mp4 \\
        --output data/outputs/result.mp4 \\
        --weights yolov8n.pt

    football-tracker export \\
        --weights yolov8n.pt \\
        --output player_detector.onnx \\
        --opset 17
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.logging import RichHandler

from football_tracker import __version__

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
)
logger = logging.getLogger("football_tracker")

app = typer.Typer(
    name="football-tracker",
    help="Flag-football 2D radar pipeline.",
    add_completion=False,
)


# ── `run` command ──────────────────────────────────────────────────────────────

@app.command()
def run(
    source: Annotated[
        Path,
        typer.Option("--source", "-s", help="Path to input video file."),
    ] = Path("data/videos/input.mp4"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Path for the annotated output video."),
    ] = Path("data/outputs/output.mp4"),
    weights: Annotated[
        Path,
        typer.Option("--weights", "-w", help="Detector weights (.pt or .onnx)."),
    ] = Path("yolov8n.pt"),
    backend: Annotated[
        str,
        typer.Option("--backend", help="Detector backend: 'ultralytics' or 'onnxruntime'."),
    ] = "ultralytics",
    device: Annotated[
        str,
        typer.Option("--device", help="Torch device string, e.g. 'cpu', 'cuda:0'."),
    ] = "cuda:0",
    conf: Annotated[
        float,
        typer.Option("--conf", help="Detection confidence threshold."),
    ] = 0.35,
    track_buffer: Annotated[
        int,
        typer.Option("--track-buffer", help="Frames to keep a lost tracklet alive."),
    ] = 30,
    homography_method: Annotated[
        str,
        typer.Option("--homography", help="Homography method: 'auto' or 'manual'."),
    ] = "auto",
    keypoints_yaml: Annotated[
        Optional[Path],
        typer.Option("--keypoints-yaml", help="YAML with manual keypoint annotations."),
    ] = None,
    show: Annotated[
        bool,
        typer.Option("--show/--no-show", help="Display live preview window."),
    ] = False,
) -> None:
    """Run the full detection → tracking → radar pipeline on a video."""
    from football_tracker.config import TrackerConfig
    from football_tracker.pipeline import Pipeline

    cfg = TrackerConfig(
        source=source,
        output=output,
        weights=weights,
        detector_backend=backend,
        device=device,
        confidence_threshold=conf,
        track_buffer=track_buffer,
        homography_method=homography_method,
        keypoints_yaml=keypoints_yaml,
        show=show,
    )

    logger.info("football-tracker v%s", __version__)
    Pipeline(cfg).run()


# ── `export` command ───────────────────────────────────────────────────────────

@app.command()
def export(
    weights: Annotated[
        Path,
        typer.Option("--weights", "-w", help="Source PyTorch weights (.pt)."),
    ] = Path("yolov8n.pt"),
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination .onnx file path."),
    ] = Path("player_detector.onnx"),
    opset: Annotated[
        int,
        typer.Option("--opset", help="ONNX opset version."),
    ] = 17,
    input_size: Annotated[
        int,
        typer.Option("--input-size", help="Model input spatial resolution."),
    ] = 640,
    dynamic: Annotated[
        bool,
        typer.Option("--dynamic/--static", help="Export with dynamic batch axis."),
    ] = False,
    simplify: Annotated[
        bool,
        typer.Option("--simplify/--no-simplify", help="Run onnxsim graph simplification."),
    ] = True,
    half: Annotated[
        bool,
        typer.Option("--half/--fp32", help="Export in FP16 precision."),
    ] = False,
    device: Annotated[
        str,
        typer.Option("--device", help="Torch device used during tracing."),
    ] = "cpu",
) -> None:
    """Export a YOLO / RT-DETR PyTorch model to ONNX format."""
    from football_tracker.export.onnx_exporter import export_to_onnx

    logger.info("football-tracker v%s – export mode", __version__)
    result = export_to_onnx(
        weights=weights,
        output=output,
        opset=opset,
        input_size=input_size,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
        device=device,
    )
    typer.echo(f"✅  ONNX model saved: {result}")


# ── `version` command ──────────────────────────────────────────────────────────

@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(f"football-tracker {__version__}")


if __name__ == "__main__":
    app()
