"""
ONNX Runtime detector backend.

Runs inference with ``onnxruntime`` directly, bypassing PyTorch.
This is the preferred backend for production / Triton deployments.
"""

from __future__ import annotations

import numpy as np

from football_tracker.detection.base import BaseDetector, Detection


_COCO_NAMES: dict[int, str] = {0: "person"}


class ONNXDetector(BaseDetector):
    """Player detector that runs an exported ONNX model with ONNXRuntime.

    The model is expected to follow the standard Ultralytics export layout:
    - Input  : ``images``  – float32 (1, 3, H, W), normalised to [0, 1].
    - Output : ``output0`` – float32 (1, 84, 8400) for YOLOv8-style heads
                             or equivalent.

    Parameters
    ----------
    onnx_path : str
        Filesystem path to the ``.onnx`` model file.
    confidence_threshold : float
        Minimum score to keep a box.
    iou_threshold : float
        IoU threshold for non-maximum suppression.
    input_size : int
        Spatial dimension expected by the model (square).
    providers : list[str] | None
        ONNXRuntime execution providers, e.g.
        ``['CUDAExecutionProvider', 'CPUExecutionProvider']``.
        Defaults to CUDA → CPU fallback.
    """

    def __init__(
        self,
        onnx_path: str,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        providers: list[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "Install 'onnxruntime-gpu' to use ONNXDetector: "
                "pip install onnxruntime-gpu"
            ) from exc

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.conf = confidence_threshold
        self.iou = iou_threshold
        self.input_size = input_size
        self._input_name: str = self.session.get_inputs()[0].name

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run ONNX inference on a BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image, shape (H, W, 3), dtype uint8.

        Returns
        -------
        list[Detection]
            Non-maximum-suppressed detections.
        """
        blob, scale_x, scale_y = self._preprocess(frame)
        raw = self.session.run(None, {self._input_name: blob})[0]  # (1, 84, 8400)
        return self._postprocess(raw, scale_x, scale_y)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _preprocess(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """Resize, normalise and convert to CHW float32 blob.

        Parameters
        ----------
        frame : np.ndarray
            Input BGR frame.

        Returns
        -------
        blob : np.ndarray
            Float32 array with shape (1, 3, input_size, input_size).
        scale_x : float
            Width scaling factor to map back to original coordinates.
        scale_y : float
            Height scaling factor to map back to original coordinates.
        """
        import cv2  # local import to keep module-level deps minimal

        h_orig, w_orig = frame.shape[:2]
        resized = cv2.resize(frame, (self.input_size, self.input_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)
        scale_x = w_orig / self.input_size
        scale_y = h_orig / self.input_size
        return blob, scale_x, scale_y

    def _postprocess(
        self,
        raw: np.ndarray,
        scale_x: float,
        scale_y: float,
    ) -> list[Detection]:
        """Decode YOLOv8 raw output and apply NMS.

        Parameters
        ----------
        raw : np.ndarray
            Model output tensor, shape (1, num_classes+4, num_anchors).
        scale_x : float
            Horizontal scale factor (model → original).
        scale_y : float
            Vertical scale factor (model → original).

        Returns
        -------
        list[Detection]
            Filtered and NMS-ed detections.
        """
        import cv2

        preds = raw[0].T  # (num_anchors, num_classes+4)
        boxes_xywh = preds[:, :4]
        scores = preds[:, 4:]  # (num_anchors, num_classes)

        cls_ids = np.argmax(scores, axis=1)
        confidences = scores[np.arange(len(cls_ids)), cls_ids]

        mask = (confidences >= self.conf) & (cls_ids == 0)  # person only
        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        cls_ids = cls_ids[mask]

        if len(boxes_xywh) == 0:
            return []

        # Convert cx,cy,w,h → x1,y1,x2,y2 and rescale
        half_w = boxes_xywh[:, 2] / 2
        half_h = boxes_xywh[:, 3] / 2
        x1 = (boxes_xywh[:, 0] - half_w) * scale_x
        y1 = (boxes_xywh[:, 1] - half_h) * scale_y
        x2 = (boxes_xywh[:, 0] + half_w) * scale_x
        y2 = (boxes_xywh[:, 1] + half_h) * scale_y

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        # OpenCV NMS expects [x, y, w, h]
        boxes_xywh_cv = np.stack(
            [x1, y1, x2 - x1, y2 - y1], axis=1
        ).tolist()
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh_cv,
            confidences.tolist(),
            self.conf,
            self.iou,
        )
        indices = np.array(indices).flatten() if len(indices) > 0 else []

        detections: list[Detection] = []
        for i in indices:
            detections.append(
                Detection(
                    bbox_xyxy=boxes_xyxy[i],
                    confidence=float(confidences[i]),
                    class_id=int(cls_ids[i]),
                    class_name=_COCO_NAMES.get(int(cls_ids[i]), "person"),
                )
            )
        return detections
