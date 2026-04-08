"""
Unit tests for the detection module.
"""

import numpy as np
import pytest

from football_tracker.detection.base import Detection


class TestDetection:
    """Tests for the Detection dataclass."""

    def _make_detection(self, x1=100.0, y1=200.0, x2=200.0, y2=400.0) -> Detection:
        return Detection(
            bbox_xyxy=np.array([x1, y1, x2, y2]),
            confidence=0.85,
            class_id=0,
            class_name="person",
        )

    def test_foot_point_is_bottom_center(self):
        """foot_point must be the midpoint of the bottom edge."""
        det = self._make_detection(100, 200, 200, 400)
        fx, fy = det.foot_point
        assert fx == pytest.approx(150.0)
        assert fy == pytest.approx(400.0)

    def test_center(self):
        """center must be the bbox centroid."""
        det = self._make_detection(100, 200, 200, 400)
        cx, cy = det.center
        assert cx == pytest.approx(150.0)
        assert cy == pytest.approx(300.0)

    def test_confidence_range(self):
        """Confidence must be stored as-is."""
        det = self._make_detection()
        assert 0.0 <= det.confidence <= 1.0
