"""
Annotated camera-view frame renderer.

Draws bounding boxes, player IDs, confidence scores and foot-point
markers directly onto the original video frame.
"""

from __future__ import annotations

import colorsys
import random

import cv2
import numpy as np

from football_tracker.tracking.bytetrack import Track


# Pre-generate a deterministic palette of 50 distinct colours.
# Each player ID is mapped to a consistent colour by ID % 50.
_PALETTE: list[tuple[int, int, int]] = []
random.seed(42)
for _i in range(50):
    _h = _i / 50
    _r, _g, _b = colorsys.hsv_to_rgb(_h, 0.85, 0.95)
    _PALETTE.append((int(_b * 255), int(_g * 255), int(_r * 255)))  # BGR


def get_track_color(track_id: int) -> tuple[int, int, int]:
    """Return a deterministic BGR colour for a given track ID.

    Parameters
    ----------
    track_id : int
        Unique player track identifier.

    Returns
    -------
    tuple[int, int, int]
        BGR colour triple.
    """
    return _PALETTE[track_id % len(_PALETTE)]


def draw_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    show_confidence: bool = False,
    box_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """Overlay bounding boxes and IDs onto *frame* (in-place).

    Parameters
    ----------
    frame : np.ndarray
        BGR image to annotate.
    tracks : list[Track]
        Active tracks for the current frame.
    show_confidence : bool
        If ``True``, append the confidence score to the label.
    box_thickness : int
        Thickness of the bounding-box rectangle.
    font_scale : float
        OpenCV font scale factor.

    Returns
    -------
    np.ndarray
        The annotated frame (same object as *frame*).
    """
    for track in tracks:
        x1, y1, x2, y2 = track.bbox_xyxy.astype(int)
        color = get_track_color(track.track_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

        # Label
        label = f"#{track.track_id}"
        if show_confidence:
            label += f" {track.score:.2f}"

        (lw, lh), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        label_y = max(y1 - 4, lh + 4)
        cv2.rectangle(
            frame,
            (x1, label_y - lh - baseline - 2),
            (x1 + lw, label_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1, label_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Foot-point dot
        fx, fy = int(track.foot_point[0]), int(track.foot_point[1])
        cv2.circle(frame, (fx, fy), 4, color, -1)

    return frame
