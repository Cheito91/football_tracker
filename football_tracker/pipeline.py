"""
Core video processing pipeline.

Orchestrates the four stages of the radar pipeline:

1. **Decode** – read frames from the source video.
2. **Detect** – run the player detector on each frame.
3. **Track**  – update ByteTrack with new detections.
4. **Project** – warp foot points through the homography to the radar.
5. **Render**  – draw annotations + radar and write to the output video.

The :class:`Pipeline` class exposes a single :meth:`run` method.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from football_tracker.config import TrackerConfig
from football_tracker.detection.factory import build_detector
from football_tracker.registration.homography import HomographyEstimator
from football_tracker.registration.pitch_template import build_pitch_template
from football_tracker.tracking.bytetrack import ByteTracker
from football_tracker.visualization.annotator import draw_tracks
from football_tracker.visualization.radar import RadarRenderer, compose_side_by_side

logger = logging.getLogger(__name__)


class Pipeline:
    """End-to-end pipeline: video → annotated output + radar.

    Parameters
    ----------
    cfg : TrackerConfig
        Runtime configuration.
    """

    def __init__(self, cfg: TrackerConfig) -> None:
        self.cfg = cfg

        logger.info("Building detector (%s) …", cfg.detector_backend)
        self.detector = build_detector(cfg)

        logger.info("Initialising ByteTracker …")
        self.tracker = ByteTracker(
            track_high_thresh=cfg.track_high_thresh,
            track_low_thresh=cfg.track_low_thresh,
            track_buffer=cfg.track_buffer,
            match_thresh=cfg.match_thresh,
            reid_thresh=cfg.reid_thresh,
        )

        logger.info("Building pitch template (%g × %g m) …", cfg.pitch_length_m, cfg.pitch_width_m)
        self.pitch = build_pitch_template(
            pitch_length_m=cfg.pitch_length_m,
            pitch_width_m=cfg.pitch_width_m,
            scale=cfg.radar_scale,
        )

        # Convert world keypoints to pixel coordinates on the template
        template_kps_px = {
            name: self.pitch.world_to_pixel(x, y)
            for name, (x, y) in self.pitch.keypoints_world.items()
        }
        self.homography = HomographyEstimator(
            template_keypoints_px=template_kps_px,
            method=cfg.homography_method,
            keypoints_yaml=cfg.keypoints_yaml,
        )

        self.radar_renderer = RadarRenderer(self.pitch)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Process the full video and write the output file."""
        source = self.cfg.source
        output = self.cfg.output

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video source: {source}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(
            "Video: %s  |  %d frames  |  %.1f fps  |  %dx%d",
            source.name, total_frames, fps, frame_w, frame_h,
        )

        writer = self._build_writer(output, fps, frame_w, frame_h)

        homography_computed = False
        frame_idx = 0
        t_start = time.perf_counter()

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        ) as progress:
            task = progress.add_task("Processing", total=total_frames)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # ── Stage 1: Homography (retried every frame until found) ──
                if not homography_computed:
                    H = self.homography.compute(frame)
                    if H is not None:
                        homography_computed = True
                        logger.info("Homography found on frame %d.", frame_idx)

                # ── Stage 2: Detect ───────────────────────────────────────────
                detections = self.detector.detect(frame)

                # ── Stage 3: Track ────────────────────────────────────────────
                active_tracks = self.tracker.update(detections, frame=frame)

                # ── Stage 4 & 5: Render ───────────────────────────────────────
                annotated = draw_tracks(frame.copy(), active_tracks)
                radar = self.radar_renderer.render(active_tracks, self.homography)
                composite = compose_side_by_side(annotated, radar)

                if writer is not None:
                    writer.write(composite)

                if self.cfg.show:
                    cv2.imshow("Football Tracker", composite)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("User requested early exit.")
                        break

                frame_idx += 1
                progress.advance(task)

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        elapsed = time.perf_counter() - t_start
        avg_fps = frame_idx / elapsed if elapsed > 0 else 0
        logger.info(
            "Done. Processed %d frames in %.1f s (%.1f fps avg). Output: %s",
            frame_idx, elapsed, avg_fps, output,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_writer(
        self,
        output: Path,
        fps: float,
        orig_w: int,
        orig_h: int,
    ) -> cv2.VideoWriter | None:
        """Initialise the output VideoWriter.

        The final frame width accounts for the side-by-side composition:
        camera panel + separator + radar panel.

        Parameters
        ----------
        output : Path
            Destination video file.
        fps : float
            Frames per second.
        orig_w : int
            Original camera frame width.
        orig_h : int
            Original camera frame height.

        Returns
        -------
        cv2.VideoWriter | None
            Configured writer or ``None`` if the path is empty.
        """
        if not output or str(output) == "":
            return None

        target_h = 540
        # Camera panel width at target_h
        cam_ratio = target_h / orig_h
        cam_w = int(orig_w * cam_ratio)
        # Radar panel width at target_h
        radar_h, radar_w = self.pitch.image.shape[:2]
        radar_ratio = target_h / radar_h
        radar_panel_w = int(radar_w * radar_ratio)
        total_w = cam_w + 4 + radar_panel_w  # 4-px separator

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), fourcc, fps, (total_w, target_h))
        if not writer.isOpened():
            logger.warning("VideoWriter could not be opened for %s", output)
            return None
        return writer
