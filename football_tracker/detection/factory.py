"""
Detector factory.

Provides a single entry point to instantiate the correct detector backend
based on the supplied configuration.
"""

from football_tracker.config import TrackerConfig
from football_tracker.detection.base import BaseDetector


def build_detector(cfg: TrackerConfig) -> BaseDetector:
    """Instantiate and return a detector according to *cfg*.

    Parameters
    ----------
    cfg : TrackerConfig
        Pipeline configuration object.

    Returns
    -------
    BaseDetector
        A ready-to-use detector instance.

    Raises
    ------
    ValueError
        If an unsupported ``detector_backend`` value is encountered.
    """
    if cfg.detector_backend == "ultralytics":
        from football_tracker.detection.yolo_detector import UltralyticsDetector

        return UltralyticsDetector(
            weights=str(cfg.weights),
            confidence_threshold=cfg.confidence_threshold,
            iou_threshold=cfg.iou_threshold,
            input_size=cfg.input_size,
            device=cfg.device,
        )
    elif cfg.detector_backend == "onnxruntime":
        from football_tracker.detection.onnx_detector import ONNXDetector

        return ONNXDetector(
            onnx_path=str(cfg.weights),
            confidence_threshold=cfg.confidence_threshold,
            iou_threshold=cfg.iou_threshold,
            input_size=cfg.input_size,
        )
    else:
        raise ValueError(f"Unknown detector backend: '{cfg.detector_backend}'")
