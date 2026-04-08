"""
Flag-football 2D pitch template generator.

Produces a top-down rasterised pitch image and its corresponding
real-world keypoint coordinates used for homography estimation.

Flag Football (IFAF standard – 64 m × 37 m)
--------------------------------------------
The coordinate system has origin at the top-left corner of the pitch:
  x → along the length (64 m)
  y → along the width  (37 m)

Named keypoints (pixel coordinates in the rendered template image)
are also returned in real-world metres so they can be matched with
keypoints detected in the camera frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PitchTemplate:
    """Rasterised 2D pitch and its keypoint reference set.

    Attributes
    ----------
    image : np.ndarray
        BGR image of the pitch (top-down view), shape (H, W, 3).
    keypoints_world : dict[str, tuple[float, float]]
        Mapping from keypoint name to (x_m, y_m) real-world coordinates.
    scale : int
        Pixels per metre used when rasterising.
    pitch_length_m : float
        Pitch length in metres (x-axis).
    pitch_width_m : float
        Pitch width  in metres (y-axis).
    """

    image: np.ndarray
    keypoints_world: dict[str, tuple[float, float]]
    scale: int
    pitch_length_m: float
    pitch_width_m: float

    def world_to_pixel(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Convert real-world coordinates to pixel coordinates on the template.

        Parameters
        ----------
        x_m : float
            Position along the pitch length (metres).
        y_m : float
            Position across the pitch width (metres).

        Returns
        -------
        tuple[int, int]
            (col, row) pixel coordinates.
        """
        return int(x_m * self.scale), int(y_m * self.scale)


def build_pitch_template(
    pitch_length_m: float = 64.0,
    pitch_width_m: float = 37.0,
    scale: int = 10,
    end_zone_m: float = 8.0,
    line_color: tuple[int, int, int] = (255, 255, 255),
    grass_color: tuple[int, int, int] = (34, 139, 34),
    line_thickness: int = 2,
) -> PitchTemplate:
    """Generate a top-down pitch template image with standard markings.

    Parameters
    ----------
    pitch_length_m : float
        Total length of the pitch including end zones (metres).
    pitch_width_m : float
        Total width of the pitch (metres).
    scale : int
        Pixels per metre.
    end_zone_m : float
        Depth of each end zone in metres.
    line_color : tuple[int, int, int]
        BGR colour for pitch markings.
    grass_color : tuple[int, int, int]
        BGR colour for the pitch background.
    line_thickness : int
        Thickness of drawn lines (pixels).

    Returns
    -------
    PitchTemplate
        Rendered template with associated keypoint data.
    """
    H = int(pitch_width_m * scale)
    W = int(pitch_length_m * scale)
    img = np.full((H, W, 3), grass_color, dtype=np.uint8)

    def m2p(x: float, y: float) -> tuple[int, int]:
        """Convert metres → pixel (col, row)."""
        return int(x * scale), int(y * scale)

    # ── Outer boundary ──────────────────────────────────────────────────────
    cv2.rectangle(img, m2p(0, 0), m2p(pitch_length_m, pitch_width_m), line_color, line_thickness)

    # ── End zones ───────────────────────────────────────────────────────────
    cv2.line(img, m2p(end_zone_m, 0), m2p(end_zone_m, pitch_width_m), line_color, line_thickness)
    cv2.line(
        img,
        m2p(pitch_length_m - end_zone_m, 0),
        m2p(pitch_length_m - end_zone_m, pitch_width_m),
        line_color,
        line_thickness,
    )

    # ── Mid-field line ───────────────────────────────────────────────────────
    mid_x = pitch_length_m / 2
    cv2.line(img, m2p(mid_x, 0), m2p(mid_x, pitch_width_m), line_color, line_thickness)

    # ── Scrimmage lines (10-yd zones: every ~9.14 m inside playing area) ───
    playing_length = pitch_length_m - 2 * end_zone_m  # 48 m
    zone_length = playing_length / 4  # 4 equal zones
    for i in range(1, 4):
        x = end_zone_m + i * zone_length
        cv2.line(img, m2p(x, 0), m2p(x, pitch_width_m), line_color, 1)

    # ── Centre circle (for visual reference) ──────────────────────────────
    cx, cy = m2p(mid_x, pitch_width_m / 2)
    cv2.circle(img, (cx, cy), int(4.6 * scale), line_color, line_thickness)

    # ── Penalty spots (centre of each end zone) ───────────────────────────
    for ex in [end_zone_m / 2, pitch_length_m - end_zone_m / 2]:
        px, py = m2p(ex, pitch_width_m / 2)
        cv2.circle(img, (px, py), max(1, scale // 4), line_color, -1)

    # ── Compile keypoints (world coordinates in metres) ────────────────────
    mid_y = pitch_width_m / 2
    kps: dict[str, tuple[float, float]] = {
        # Outer corners
        "corner_tl": (0.0, 0.0),
        "corner_tr": (pitch_length_m, 0.0),
        "corner_bl": (0.0, pitch_width_m),
        "corner_br": (pitch_length_m, pitch_width_m),
        # End-zone lines (top / bottom / centre intersections)
        "endzone_left_top": (end_zone_m, 0.0),
        "endzone_left_bot": (end_zone_m, pitch_width_m),
        "endzone_left_mid": (end_zone_m, mid_y),
        "endzone_right_top": (pitch_length_m - end_zone_m, 0.0),
        "endzone_right_bot": (pitch_length_m - end_zone_m, pitch_width_m),
        "endzone_right_mid": (pitch_length_m - end_zone_m, mid_y),
        # Mid-field intersections
        "midfield_top": (mid_x, 0.0),
        "midfield_bot": (mid_x, pitch_width_m),
        "midfield_centre": (mid_x, mid_y),
        # Penalty spots
        "penalty_left": (end_zone_m / 2, mid_y),
        "penalty_right": (pitch_length_m - end_zone_m / 2, mid_y),
    }

    return PitchTemplate(
        image=img,
        keypoints_world=kps,
        scale=scale,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
    )
