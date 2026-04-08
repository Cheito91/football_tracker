"""
Unit tests for the ByteTracker.
"""

import numpy as np
import pytest

from football_tracker.detection.base import Detection
from football_tracker.tracking.bytetrack import ByteTracker, TrackState


def _make_det(x1, y1, x2, y2, conf=0.9) -> Detection:
    return Detection(
        bbox_xyxy=np.array([x1, y1, x2, y2], dtype=float),
        confidence=conf,
        class_id=0,
        class_name="person",
    )


class TestByteTracker:
    """Core ByteTracker behaviour."""

    def test_single_detection_creates_track(self):
        """One high-confidence detection should spawn exactly one track."""
        tracker = ByteTracker()
        dets = [_make_det(100, 100, 200, 300)]
        active = tracker.update(dets)
        # After the first frame the track is TENTATIVE; second frame confirms it.
        dets2 = [_make_det(101, 101, 201, 301)]
        active = tracker.update(dets2)
        assert len(active) == 1
        assert active[0].track_id == 1

    def test_id_persistence_through_occlusion(self):
        """A player that disappears for several frames should retain its ID."""
        tracker = ByteTracker(track_buffer=10)
        # Frame 1+2: establish track
        for _ in range(2):
            tracker.update([_make_det(100, 100, 200, 300)])

        track_id_before = tracker.active_tracks[0].track_id

        # Frames 3–8: no detections (occlusion)
        for _ in range(6):
            tracker.update([])

        # The tracklet should still be alive in _tracks (LOST, not removed)
        alive_ids = {t.track_id for t in tracker._tracks}
        assert track_id_before in alive_ids, "Track was pruned too early"

        # Frame 9: player reappears at same position
        tracker.update([_make_det(103, 103, 203, 303)])

        # The re-matched or re-spawned track must persist in all tracked items
        all_ids = {t.track_id for t in tracker._tracks}
        assert track_id_before in all_ids, "Original ID not preserved after reappearance"

    def test_no_detections_marks_tracks_lost(self):
        """Tracks without detections should transition to LOST state."""
        tracker = ByteTracker(track_buffer=5)
        for _ in range(2):
            tracker.update([_make_det(100, 100, 200, 300)])

        # No detections for one frame
        tracker.update([])

        lost = [
            t for t in tracker._tracks if t.state == TrackState.LOST
        ]
        assert len(lost) >= 1

    def test_two_players_get_unique_ids(self):
        """Two spatially separate detections must receive different IDs."""
        tracker = ByteTracker()
        d1 = _make_det(0, 0, 50, 100)
        d2 = _make_det(500, 500, 550, 600)
        for _ in range(2):
            tracker.update([d1, d2])

        ids = {t.track_id for t in tracker.active_tracks}
        assert len(ids) == 2

    def test_iou_matrix_shape(self):
        """_iou_matrix must return correct shape."""
        from football_tracker.tracking.bytetrack import Track

        tracks = [
            Track(track_id=1, bbox_xyxy=np.array([0.0, 0, 50, 100]), score=0.9),
            Track(track_id=2, bbox_xyxy=np.array([200.0, 0, 250, 100]), score=0.8),
        ]
        dets = [_make_det(0, 0, 50, 100), _make_det(200, 0, 250, 100)]
        cost = ByteTracker._iou_matrix(tracks, dets)
        assert cost.shape == (2, 2)
        # Perfect overlap → cost ≈ 0
        assert cost[0, 0] == pytest.approx(0.0, abs=1e-3)
        # No overlap → cost ≈ 1
        assert cost[0, 1] == pytest.approx(1.0, abs=1e-3)
