"""
PyTorch → ONNX export utilities.

Wraps the Ultralytics export API and adds post-export validation
with ``onnx`` and a quick sanity check via ``onnxruntime``.

Typical usage
-------------
::

    from football_tracker.export.onnx_exporter import export_to_onnx
    export_to_onnx("yolov8n.pt", "player_detector.onnx", opset=17)

Or from the CLI::

    football-tracker export --weights yolov8n.pt --output player_detector.onnx
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def export_to_onnx(
    weights: str | Path,
    output: str | Path,
    opset: int = 17,
    input_size: int = 640,
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    device: str = "cpu",
) -> Path:
    """Export a YOLO / RT-DETR model to ONNX format.

    Parameters
    ----------
    weights : str | Path
        Path to the PyTorch ``.pt`` weights file.
    output : str | Path
        Destination ``.onnx`` file path.
    opset : int
        ONNX opset version (17 is recommended for Triton ≥ 23.09).
    input_size : int
        Square inference resolution expected by the model (pixels).
    dynamic : bool
        If ``True``, exports with dynamic batch and spatial axes
        (useful for variable-length Triton batching).
    simplify : bool
        Run ``onnxsim`` graph simplification after export.
    half : bool
        Export in FP16 precision (requires CUDA device).
    device : str
        Torch device string used during tracing.

    Returns
    -------
    Path
        Absolute path to the saved ONNX file.

    Raises
    ------
    ImportError
        If ``ultralytics`` is not installed.
    RuntimeError
        If ONNX validation fails after export.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("pip install ultralytics") from exc

    weights = Path(weights)
    output = Path(output)

    logger.info("Loading model from %s …", weights)
    model = YOLO(str(weights))

    logger.info("Exporting to ONNX (opset=%d, size=%d) …", opset, input_size)
    exported_path = model.export(
        format="onnx",
        imgsz=input_size,
        opset=opset,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
        device=device,
    )

    # Ultralytics writes the file next to the weights; move it to *output*.
    exported_path = Path(exported_path)
    if exported_path.resolve() != output.resolve():
        output.parent.mkdir(parents=True, exist_ok=True)
        exported_path.replace(output)
    exported_path = output

    logger.info("ONNX model saved to %s", exported_path)
    _validate_onnx(exported_path)
    _sanity_check_onnxruntime(exported_path, input_size)
    return exported_path


# ── Private helpers ────────────────────────────────────────────────────────────

def _validate_onnx(path: Path) -> None:
    """Validate ONNX model graph consistency.

    Parameters
    ----------
    path : Path
        Path to the ``.onnx`` file.

    Raises
    ------
    RuntimeError
        If ``onnx.checker`` reports a graph error.
    """
    try:
        import onnx

        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        logger.info("ONNX graph validation: OK (opset %d)", model.opset_import[0].version)
    except ImportError:
        logger.warning("'onnx' package not found – skipping graph validation.")
    except Exception as exc:
        raise RuntimeError(f"ONNX validation failed: {exc}") from exc


def _sanity_check_onnxruntime(path: Path, input_size: int) -> None:
    """Run a single dummy forward pass via ONNXRuntime.

    Parameters
    ----------
    path : Path
        Path to the ``.onnx`` file.
    input_size : int
        Spatial size used during export.
    """
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
        input_name = sess.get_inputs()[0].name
        dummy = np.random.rand(1, 3, input_size, input_size).astype(np.float32)
        outputs = sess.run(None, {input_name: dummy})
        logger.info(
            "ONNXRuntime sanity check: OK – output shape %s",
            [o.shape for o in outputs],
        )
    except ImportError:
        logger.warning("'onnxruntime' not found – skipping runtime sanity check.")
    except Exception as exc:
        logger.error("ONNXRuntime sanity check failed: %s", exc)
