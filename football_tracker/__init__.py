"""
football_tracker
================
Top-down tactical 2D radar pipeline for flag-football video analysis.

Modules
-------
detection    : Player detection via YOLOv8 / RT-DETR (ONNX-ready).
tracking     : Multi-object tracking with ByteTrack + Kalman re-ID.
registration : Field keypoint detection and homography estimation.
visualization: Annotated video frame and 2D radar view renderers.
export       : PyTorch → ONNX conversion utilities.
cli          : Typer-based command-line interface.
"""

__version__ = "0.1.0"
