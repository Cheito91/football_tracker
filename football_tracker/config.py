"""
Configuration management using Pydantic-Settings.

All values can be overridden via environment variables or a .env file.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TrackerConfig(BaseSettings):
    """Global runtime configuration for the football-tracker pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="FT_",
        case_sensitive=False,
    )

    # ── Detection ────────────────────────────────────────────────────────────
    weights: Path = Field(
        default=Path("yolov8n.pt"),
        description="Path to model weights (.pt or .onnx).",
    )
    detector_backend: Literal["ultralytics", "onnxruntime"] = Field(
        default="ultralytics",
        description="Inference backend: 'ultralytics' uses PyTorch; 'onnxruntime' uses ONNX.",
    )
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    input_size: int = Field(default=640, description="Square input resolution for the detector.")
    device: str = Field(default="cuda:0", description="Torch device string, e.g. 'cpu', 'cuda:0'.")

    # ── Tracking ─────────────────────────────────────────────────────────────
    track_high_thresh: float = Field(default=0.5, description="ByteTrack high-confidence threshold.")
    track_low_thresh: float = Field(default=0.1, description="ByteTrack low-confidence threshold.")
    track_buffer: int = Field(
        default=30,
        description="Frames to keep a lost tracklet alive (helps with occlusion re-ID).",
    )
    match_thresh: float = Field(default=0.8, description="ByteTrack IoU+dist match threshold for active tracks.")
    reid_thresh: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "Re-ID threshold for LOST tracks, expressed as a fraction of the frame "
            "diagonal.  0.15 ≈ 200 px on a 1146×642 frame.  Uses centre-distance "
            "only (no IoU) so Kalman drift does not block valid re-associations."
        ),
    )

    # ── Field Registration ────────────────────────────────────────────────────
    pitch_width_m: float = Field(default=64.0, description="Real pitch width in metres.")
    pitch_length_m: float = Field(default=37.0, description="Real pitch length in metres.")
    radar_scale: int = Field(
        default=10,
        description="Pixels per metre in the output radar image.",
    )
    homography_method: Literal["manual", "auto"] = Field(
        default="auto",
        description=(
            "'auto' uses line/keypoint detection; "
            "'manual' reads keypoints from a YAML annotation file."
        ),
    )
    keypoints_yaml: Path | None = Field(
        default=None,
        description="Path to a YAML file with manually annotated keypoints (required when method='manual').",
    )

    # ── Video I/O ─────────────────────────────────────────────────────────────
    source: Path = Field(default=Path("data/videos/input.mp4"))
    output: Path = Field(default=Path("data/outputs/output.mp4"))
    show: bool = Field(default=False, description="Display frames in a GUI window.")

    # ── Export ────────────────────────────────────────────────────────────────
    onnx_opset: int = Field(default=17, description="ONNX opset version for export.")
    onnx_output: Path = Field(default=Path("player_detector.onnx"))

    @field_validator("output", mode="before")
    @classmethod
    def ensure_output_dir(cls, v: Path) -> Path:
        """Create the output directory if it does not exist."""
        path = Path(v)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
