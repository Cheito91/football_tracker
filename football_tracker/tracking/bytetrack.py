"""
ByteTrack-inspired multi-object tracker.

Reference
---------
Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box",
ECCV 2022. https://arxiv.org/abs/2110.06864

Key design decisions
--------------------
* Two-threshold cascade.
* Kalman filter constant-velocity model.
* IoU + centre-distance cost.
* Frame-normalised re-ID cost for the LOST pass.
* LOST-track guard: reserves detections claimed by LOST tracks before step 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_tracker.detection.base import Detection
from football_tracker.tracking.kalman import BBoxKalmanFilter


class TrackState(Enum):
    TENTATIVE = auto()
    CONFIRMED = auto()
    LOST = auto()
    REMOVED = auto()


@dataclass
class Track:
    """Single tracked player."""

    track_id: int
    bbox_xyxy: np.ndarray
    score: float
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1
    age: int = 1
    frames_since_update: int = 0
    kalman: BBoxKalmanFilter = field(init=False)

    def __post_init__(self) -> None:
        self.kalman = BBoxKalmanFilter(self.bbox_xyxy)

    @property
    def predicted_bbox(self) -> np.ndarray:
        return self.kalman.predict()

    def update(self, det: Detection) -> None:
        self.bbox_xyxy = self.kalman.update(det.bbox_xyxy)
        self.score = det.confidence
        self.hits += 1
        self.age += 1
        self.frames_since_update = 0
        if self.state == TrackState.TENTATIVE and self.hits >= 2:
            self.state = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        self.frames_since_update += 1
        self.age += 1
        if self.state == TrackState.TENTATIVE:
            self.state = TrackState.REMOVED
        else:
            self.state = TrackState.LOST

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox_xyxy
        return float((x1 + x2) / 2), float(y2)


class ByteTracker:
    """Two-threshold cascade tracker following ByteTrack."""

    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        reid_thresh: float = 0.15,
    ) -> None:
        self.high_thresh = track_high_thresh
        self.low_thresh = track_low_thresh
        self.buffer = track_buffer
        self.match_thresh = match_thresh
        self.reid_thresh = reid_thresh

        self._tracks: list[Track] = []
        self._next_id: int = 1

    @property
    def active_tracks(self) -> list[Track]:
        return [t for t in self._tracks if t.state == TrackState.CONFIRMED]

    def update(
        self,
        detections: list[Detection],
        frame: np.ndarray | None = None,
    ) -> list[Track]:
        # 1. Predict
        for track in self._tracks:
            track.predicted_bbox

        # 2. Partition
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d for d in detections
            if self.low_thresh <= d.confidence < self.high_thresh
        ]

        active = [t for t in self._tracks if t.state != TrackState.REMOVED]
        confirmed = [t for t in active if t.state == TrackState.CONFIRMED]
        tentative = [t for t in active if t.state == TrackState.TENTATIVE]

        frame_wh: tuple[int, int] = (
            (frame.shape[1], frame.shape[0]) if frame is not None else (1280, 720)
        )

        # 3. First association: confirmed <-> high dets
        #    Guard: reserve dets strongly claimed by LOST tracks
        lost_pre = [t for t in self._tracks if t.state == TrackState.LOST]
        reserved_dets: set[int] = set()
        if lost_pre and high_dets:
            reid_pre = self._reid_cost_matrix(lost_pre, high_dets, frame_wh)
            conf_spatial = (
                self._iou_matrix(confirmed, high_dets)
                if confirmed else None
            )
            for d_i in range(len(high_dets)):
                best_lost = float(reid_pre[:, d_i].min())
                best_conf = (
                    float(conf_spatial[:, d_i].min())
                    if conf_spatial is not None and conf_spatial.size
                    else 1.0
                )
                if best_lost <= self.reid_thresh * 0.5 and best_conf > 0.45:
                    reserved_dets.add(d_i)

        free_high_dets = [d for i, d in enumerate(high_dets) if i not in reserved_dets]
        free_high_idx  = [i for i in range(len(high_dets)) if i not in reserved_dets]

        matched_conf, unmatched_conf_t, unmatched_free_d = self._associate(
            confirmed, free_high_dets, self.match_thresh
        )
        for t_idx, d_idx in matched_conf:
            confirmed[t_idx].update(free_high_dets[d_idx])

        unmatched_high_d = (
            [free_high_idx[i] for i in unmatched_free_d]
            + sorted(reserved_dets)
        )

        # 4. Second association: unmatched confirmed <-> low dets
        unmatched_confirmed = [confirmed[i] for i in unmatched_conf_t]
        matched_low, _, _ = self._associate(
            unmatched_confirmed, low_dets, self.match_thresh
        )
        matched_low_t_idx_set = {t_idx for t_idx, _ in matched_low}
        for t_idx, d_idx in matched_low:
            unmatched_confirmed[t_idx].update(low_dets[d_idx])
        for local_idx, track in enumerate(unmatched_confirmed):
            if local_idx not in matched_low_t_idx_set:
                track.mark_missed()

        # 5. Third association: tentative <-> remaining high dets
        remaining_high = [high_dets[i] for i in unmatched_high_d]
        matched_tent, unmatched_tent_t, remaining_new_idx = self._associate(
            tentative, remaining_high, self.match_thresh
        )
        for t_idx, d_idx in matched_tent:
            tentative[t_idx].update(remaining_high[d_idx])
        for i in unmatched_tent_t:
            tentative[i].mark_missed()

        # 5.5 Re-ID: LOST tracks <-> still-unmatched high dets
        lost_tracks = [t for t in self._tracks if t.state == TrackState.LOST]
        unmatched_after_tent = [remaining_high[i] for i in remaining_new_idx]
        matched_reid, _, remaining_new_idx2 = self._associate_reid(
            lost_tracks,
            unmatched_after_tent,
            self.reid_thresh,
            frame_wh=frame_wh,
        )
        for t_idx, d_idx in matched_reid:
            lost_tracks[t_idx].update(unmatched_after_tent[d_idx])
            lost_tracks[t_idx].state = TrackState.CONFIRMED
        final_new_dets = [unmatched_after_tent[i] for i in remaining_new_idx2]

        # 6. Spawn new tracks
        for det in final_new_dets:
            self._tracks.append(
                Track(
                    track_id=self._next_id,
                    bbox_xyxy=det.bbox_xyxy.copy(),
                    score=det.confidence,
                )
            )
            self._next_id += 1

        # 7. Prune
        self._tracks = [
            t for t in self._tracks
            if not (
                t.state == TrackState.REMOVED
                or (t.state == TrackState.LOST and t.frames_since_update > self.buffer)
            )
        ]

        return self.active_tracks

    # ------------------------------------------------------------------

    @staticmethod
    def _iou_matrix(tracks: list[Track], detections: list[Detection]) -> np.ndarray:
        """Cost = 0.5*(1-IoU) + 0.5*normalised_centre_distance."""
        if not tracks or not detections:
            return np.empty((len(tracks), len(detections)))

        t_boxes = np.array([t.kalman.state_xyxy for t in tracks])
        d_boxes = np.array([d.bbox_xyxy for d in detections])

        xx1 = np.maximum(t_boxes[:, None, 0], d_boxes[None, :, 0])
        yy1 = np.maximum(t_boxes[:, None, 1], d_boxes[None, :, 1])
        xx2 = np.minimum(t_boxes[:, None, 2], d_boxes[None, :, 2])
        yy2 = np.minimum(t_boxes[:, None, 3], d_boxes[None, :, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_t = (t_boxes[:, 2] - t_boxes[:, 0]) * (t_boxes[:, 3] - t_boxes[:, 1])
        area_d = (d_boxes[:, 2] - d_boxes[:, 0]) * (d_boxes[:, 3] - d_boxes[:, 1])
        union = area_t[:, None] + area_d[None, :] - inter + 1e-6
        iou_cost = 1.0 - inter / union

        t_cx = (t_boxes[:, 0] + t_boxes[:, 2]) / 2
        t_cy = (t_boxes[:, 1] + t_boxes[:, 3]) / 2
        d_cx = (d_boxes[:, 0] + d_boxes[:, 2]) / 2
        d_cy = (d_boxes[:, 1] + d_boxes[:, 3]) / 2
        dx = t_cx[:, None] - d_cx[None, :]
        dy = t_cy[:, None] - d_cy[None, :]
        t_diag = np.sqrt(
            (t_boxes[:, 2] - t_boxes[:, 0]) ** 2
            + (t_boxes[:, 3] - t_boxes[:, 1]) ** 2
        )
        d_diag = np.sqrt(
            (d_boxes[:, 2] - d_boxes[:, 0]) ** 2
            + (d_boxes[:, 3] - d_boxes[:, 1]) ** 2
        )
        mean_diag = (t_diag[:, None] + d_diag[None, :]) / 2 + 1e-6
        dist_cost = np.clip(np.sqrt(dx ** 2 + dy ** 2) / mean_diag, 0.0, 1.0)

        return 0.5 * iou_cost + 0.5 * dist_cost

    @staticmethod
    def _reid_cost_matrix(
        tracks: list[Track],
        detections: list[Detection],
        frame_wh: tuple[int, int],
    ) -> np.ndarray:
        """Centre distance normalised by frame diagonal."""
        if not tracks or not detections:
            return np.empty((len(tracks), len(detections)))

        t_boxes = np.array([t.kalman.state_xyxy for t in tracks])
        d_boxes = np.array([d.bbox_xyxy for d in detections])

        t_cx = (t_boxes[:, 0] + t_boxes[:, 2]) / 2
        t_cy = (t_boxes[:, 1] + t_boxes[:, 3]) / 2
        d_cx = (d_boxes[:, 0] + d_boxes[:, 2]) / 2
        d_cy = (d_boxes[:, 1] + d_boxes[:, 3]) / 2

        dx = t_cx[:, None] - d_cx[None, :]
        dy = t_cy[:, None] - d_cy[None, :]
        frame_diag = np.sqrt(frame_wh[0] ** 2 + frame_wh[1] ** 2) + 1e-6
        return np.sqrt(dx ** 2 + dy ** 2) / frame_diag

    @staticmethod
    def _associate(
        tracks: list[Track],
        detections: list[Detection],
        thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost = ByteTracker._iou_matrix(tracks, detections)
        row_ind, col_ind = linear_sum_assignment(cost)

        matched, matched_t, matched_d = [], set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= thresh:
                matched.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [i for i in range(len(detections)) if i not in matched_d]
        return matched, unmatched_t, unmatched_d

    @staticmethod
    def _associate_reid(
        tracks: list[Track],
        detections: list[Detection],
        thresh: float,
        frame_wh: tuple[int, int],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost = ByteTracker._reid_cost_matrix(tracks, detections, frame_wh)
        row_ind, col_ind = linear_sum_assignment(cost)

        matched, matched_t, matched_d = [], set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= thresh:
                matched.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [i for i in range(len(detections)) if i not in matched_d]
        return matched, unmatched_t, unmatched_d
