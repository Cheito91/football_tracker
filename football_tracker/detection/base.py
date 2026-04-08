"""
Base detector interface.

All concrete detectors must implement :class:`BaseDetector`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    """Single detection result.

    Attributes
    ----------
    bbox_xyxy : np.ndarray
        Bounding box in [x1, y1, x2, y2] pixel format.
    confidence : float
        Detection confidence score in [0, 1].
    class_id : int
        Predicted class index.
    class_name : str
        Human-readable class label.
    """

    bbox_xyxy: np.ndarray
    confidence: float
    class_id: int
    class_name: str

    @property
    def foot_point(self) -> tuple[float, float]:
        """Return the midpoint of the bottom edge of the bounding box (foot position).

        Returns
        -------
        tuple[float, float]
            (x, y) pixel coordinates of the estimated foot contact point.
        """
        x1, y1, x2, y2 = self.bbox_xyxy
        return float((x1 + x2) / 2), float(y2)

    @property
    def center(self) -> tuple[float, float]:
        """Return the bounding-box center.

        Returns
        -------
        tuple[float, float]
            (cx, cy) pixel coordinates.
        """
        x1, y1, x2, y2 = self.bbox_xyxy
        return float((x1 + x2) / 2), float((y1 + y2) / 2)


class BaseDetector(ABC):
    """Abstract base class for all player detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            Input image in BGR format, shape (H, W, 3).

        Returns
        -------
        list[Detection]
            List of detections found in the frame.
        """
        ...
