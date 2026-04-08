"""
Kalman filter for a constant-velocity bounding-box state model.

State vector: [cx, cy, aspect_ratio, height, vx, vy, va, vh]

This is a stripped-down version of the filter used in SORT/DeepSORT,
retained here to avoid a hard dependency on older SORT codebases.
"""

from __future__ import annotations

import numpy as np
from filterpy.kalman import KalmanFilter


class BBoxKalmanFilter:
    """Kalman filter that tracks a single bounding box over time.

    The state is represented as
    ``[cx, cy, s, r, cx', cy', s', r']``
    where ``s`` is the box area and ``r`` is the aspect ratio (both
    assumed to be constant in the absence of measurements).

    Parameters
    ----------
    initial_bbox : np.ndarray
        Initial bounding box in [x1, y1, x2, y2] format.
    """

    # Shared noise matrices (class-level to avoid repeated allocation)
    _std_weight_position: float = 1.0 / 20
    _std_weight_velocity: float = 1.0 / 160

    def __init__(self, initial_bbox: np.ndarray) -> None:
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        # State transition matrix (constant velocity model)
        # State: [cx, cy, s, r, vcx, vcy, vs]  (dim_x=7)
        # The velocity components add to each position component per step.
        self.kf.F = np.eye(7)
        # cx  += vcx (col 4), cy += vcy (col 5), s += vs (col 6)
        self.kf.F[0, 4] = 1.0  # cx  += vcx
        self.kf.F[1, 5] = 1.0  # cy  += vcy
        self.kf.F[2, 6] = 1.0  # s   += vs

        # Observation matrix (we observe cx, cy, s, r)
        self.kf.H = np.eye(4, 7)

        # Measurement noise
        self.kf.R[2:, 2:] *= 10.0

        # Initial uncertainty
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0

        # Process noise
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = self._xyxy_to_z(initial_bbox)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self) -> np.ndarray:
        """Advance the state estimate one time step.

        Returns
        -------
        np.ndarray
            Predicted bounding box in [x1, y1, x2, y2] format.
        """
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] = 0.0
        self.kf.predict()
        return self._z_to_xyxy(self.kf.x[:4])

    def update(self, bbox: np.ndarray) -> np.ndarray:
        """Correct state with a new measurement.

        Parameters
        ----------
        bbox : np.ndarray
            Measured bounding box in [x1, y1, x2, y2] format.

        Returns
        -------
        np.ndarray
            Updated bounding box in [x1, y1, x2, y2] format.
        """
        self.kf.update(self._xyxy_to_z(bbox))
        return self._z_to_xyxy(self.kf.x[:4])

    @property
    def state_xyxy(self) -> np.ndarray:
        """Current state estimate as [x1, y1, x2, y2]."""
        return self._z_to_xyxy(self.kf.x[:4])

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _xyxy_to_z(bbox: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to measurement vector [cx, cy, s, r]."""
        x1, y1, x2, y2 = bbox.flatten()
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        s = (x2 - x1) * (y2 - y1)
        r = (x2 - x1) / (y2 - y1 + 1e-6)
        return np.array([cx, cy, s, r], dtype=float).reshape(4, 1)

    @staticmethod
    def _z_to_xyxy(z: np.ndarray) -> np.ndarray:
        """Convert measurement vector [cx, cy, s, r] to [x1, y1, x2, y2]."""
        flat = z.flatten()
        cx, cy, s, r = float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3])
        w = np.sqrt(max(s * r, 0))
        h = s / (w + 1e-6)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
