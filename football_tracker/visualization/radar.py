"""
2D radar (birds-eye view) renderer.

Takes projected foot-point coordinates on the pitch template and renders
each player as a coloured dot with its ID.  The radar is composited
side-by-side with the annotated camera frame to produce the final output.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from football_tracker.registration.pitch_template import PitchTemplate
from football_tracker.tracking.bytetrack import Track
from football_tracker.visualization.annotator import get_track_color

if TYPE_CHECKING:
    from football_tracker.registration.homography import HomographyEstimator


class RadarRenderer:
    """Renders a 2D top-down radar view of the pitch.

    Parameters
    ----------
    template : PitchTemplate
        Pre-generated pitch template with world-to-pixel mapping.
    dot_radius : int
        Radius of the player dot on the radar (pixels).
    label_font_scale : float
        Font scale for the ID label next to each dot.
    """

    def __init__(
        self,
        template: PitchTemplate,
        dot_radius: int = 8,
        label_font_scale: float = 0.5,
    ) -> None:
        self.template = template
        self.dot_radius = dot_radius
        self.font_scale = label_font_scale

    def render(
        self,
        tracks: list[Track],
        homography_estimator: "HomographyEstimator",
    ) -> np.ndarray:
        """Produce a radar frame for the current set of active tracks.

        Parameters
        ----------
        tracks : list[Track]
            Active player tracks.
        homography_estimator : HomographyEstimator
            Estimator with a valid computed homography.

        Returns
        -------
        np.ndarray
            BGR radar image (same size as the template).
        """
        radar = self.template.image.copy()

        for track in tracks:
            foot_x, foot_y = track.foot_point
            projected = homography_estimator.project_point(foot_x, foot_y)
            if projected is None:
                continue
            px, py = int(projected[0]), int(projected[1])

            # Clamp to image bounds
            h, w = radar.shape[:2]
            if not (0 <= px < w and 0 <= py < h):
                continue

            color = get_track_color(track.track_id)
            cv2.circle(radar, (px, py), self.dot_radius, color, -1)
            cv2.circle(radar, (px, py), self.dot_radius + 1, (0, 0, 0), 1)  # outline

            label = f"#{track.track_id}"
            cv2.putText(
                radar,
                label,
                (px + self.dot_radius + 2, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return radar


def compose_side_by_side(
    camera_frame: np.ndarray,
    radar_frame: np.ndarray,
    target_height: int = 540,
) -> np.ndarray:
    """Resize both frames to the same height and concatenate horizontally.

    Parameters
    ----------
    camera_frame : np.ndarray
        Annotated camera-view BGR frame.
    radar_frame : np.ndarray
        Rendered radar BGR frame.
    target_height : int
        Output height for both panels (pixels).

    Returns
    -------
    np.ndarray
        Single BGR image with camera view on the left and radar on the right.
    """

    def _resize_to_height(img: np.ndarray, h: int) -> np.ndarray:
        ratio = h / img.shape[0]
        new_w = int(img.shape[1] * ratio)
        return cv2.resize(img, (new_w, h), interpolation=cv2.INTER_LINEAR)

    cam_resized = _resize_to_height(camera_frame, target_height)
    radar_resized = _resize_to_height(radar_frame, target_height)

    # Add a thin separator line
    sep = np.zeros((target_height, 4, 3), dtype=np.uint8)
    return np.concatenate([cam_resized, sep, radar_resized], axis=1)
