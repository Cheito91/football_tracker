"""
Unit tests for pitch template generation and homography helpers.
"""

import numpy as np
import pytest

from football_tracker.registration.pitch_template import build_pitch_template


class TestPitchTemplate:
    """Tests for the PitchTemplate builder."""

    def test_image_dimensions(self):
        """Template image shape must match scale × pitch dimensions."""
        scale = 10
        tmpl = build_pitch_template(pitch_length_m=64.0, pitch_width_m=37.0, scale=scale)
        expected_h = int(37.0 * scale)
        expected_w = int(64.0 * scale)
        assert tmpl.image.shape[:2] == (expected_h, expected_w)

    def test_image_is_bgr(self):
        """Template image must be a 3-channel BGR array."""
        tmpl = build_pitch_template()
        assert tmpl.image.ndim == 3
        assert tmpl.image.shape[2] == 3

    def test_keypoints_within_bounds(self):
        """All world keypoints must be inside the pitch dimensions."""
        tmpl = build_pitch_template(pitch_length_m=64.0, pitch_width_m=37.0)
        for name, (x, y) in tmpl.keypoints_world.items():
            assert 0.0 <= x <= 64.0, f"{name}: x={x} out of bounds"
            assert 0.0 <= y <= 37.0, f"{name}: y={y} out of bounds"

    def test_world_to_pixel(self):
        """world_to_pixel must correctly scale coordinates."""
        scale = 10
        tmpl = build_pitch_template(pitch_length_m=64.0, pitch_width_m=37.0, scale=scale)
        px, py = tmpl.world_to_pixel(32.0, 18.5)
        assert px == 320
        assert py == 185

    def test_required_keypoints_present(self):
        """Mandatory keypoints must always be present in the template."""
        tmpl = build_pitch_template()
        required = {"corner_tl", "corner_tr", "corner_bl", "corner_br", "midfield_centre"}
        assert required.issubset(tmpl.keypoints_world.keys())


class TestHomographyEstimator:
    """Tests for HomographyEstimator with synthetic data."""

    def _build_estimator(self):
        from football_tracker.registration.homography import HomographyEstimator

        # Minimal 4 corner keypoints in template pixel space
        tmpl_kps = {
            "corner_tl": (0, 0),
            "corner_tr": (640, 0),
            "corner_br": (640, 370),
            "corner_bl": (0, 370),
        }
        return HomographyEstimator(
            template_keypoints_px=tmpl_kps,
            method="manual",
            keypoints_yaml=None,  # will be mocked
        )

    def test_project_point_returns_none_before_compute(self):
        """project_point must return None if no homography has been computed."""
        estimator = self._build_estimator()
        result = estimator.project_point(100.0, 200.0)
        assert result is None

    def test_identity_homography(self):
        """With identity-like mapping (src == dst), projected ≈ original."""
        from football_tracker.registration.homography import HomographyEstimator
        import cv2

        # Build estimator and inject a known homography manually
        estimator = self._build_estimator()
        estimator._H = np.eye(3, dtype=np.float64)

        pt = estimator.project_point(100.0, 200.0)
        assert pt is not None
        assert pt[0] == pytest.approx(100.0, abs=0.5)
        assert pt[1] == pytest.approx(200.0, abs=0.5)
