"""
Ultralytics-backend detector (YOLOv8 / YOLOv10 / RT-DETR).

Uses the ``ultralytics`` Python API, which handles both PyTorch weights
(.pt) and ONNX weights transparently.
"""

from __future__ import annotations

import numpy as np

from football_tracker.detection.base import BaseDetector, Detection


class UltralyticsDetector(BaseDetector):
    """Detector wrapping Ultralytics YOLO / RT-DETR models.

    Parameters
    ----------
    weights : str
        Path to model weights (.pt or .onnx).
    confidence_threshold : float
        Minimum confidence score to keep a detection.
    iou_threshold : float
        IoU threshold for non-maximum suppression.
    input_size : int
        Square inference resolution (pixels).
    device : str
        Torch device string, e.g. ``'cuda:0'`` or ``'cpu'``.
    target_classes : list[int] | None
        COCO class IDs to keep. Defaults to ``[0]`` (person only).
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        device: str = "cuda:0",
        target_classes: list[int] | None = None,
    ) -> None:
        # Lazy import so the module can be loaded without ultralytics installed
        # in environments that only use the ONNX backend.
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Install the 'ultralytics' package to use UltralyticsDetector: "
                "pip install ultralytics"
            ) from exc

        self.model = YOLO(weights)
        self.conf = confidence_threshold
        self.iou = iou_threshold
        self.imgsz = input_size
        self.device = device
        self.target_classes: list[int] = target_classes if target_classes is not None else [0]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on a BGR frame using the Ultralytics engine.

        Parameters
        ----------
        frame : np.ndarray
            BGR image with shape (H, W, 3).

        Returns
        -------
        list[Detection]
            Filtered detections (person class only by default).
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.target_classes,
            verbose=False,
        )

        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(float)
                conf = float(box.conf[0].cpu())
                cls_id = int(box.cls[0].cpu())
                cls_name = result.names.get(cls_id, str(cls_id))
                detections.append(
                    Detection(
                        bbox_xyxy=xyxy,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=cls_name,
                    )
                )
        return detections
