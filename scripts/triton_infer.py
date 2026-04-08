"""
Example client script for the Triton Inference Server deployment.

Sends a single video frame to the ``player_detector`` model served by
Triton and prints the raw output tensor shape.

Usage
-----
::

    python scripts/triton_infer.py \\
        --image data/videos/frame.jpg \\
        --url  localhost:8001
"""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def preprocess(image_path: str, size: int = 640) -> np.ndarray:
    """Load and prepare an image for Triton inference.

    Parameters
    ----------
    image_path : str
        Path to the input image file.
    size : int
        Target square resolution.

    Returns
    -------
    np.ndarray
        Float32 array of shape (1, 3, size, size), values in [0, 1].
    """
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    frame = cv2.resize(frame, (size, size))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) / 255.0
    return blob.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)


def infer(url: str, model_name: str, blob: np.ndarray) -> list[np.ndarray]:
    """Send a pre-processed blob to Triton and retrieve outputs.

    Parameters
    ----------
    url : str
        Triton gRPC endpoint, e.g. ``'localhost:8001'``.
    model_name : str
        Deployed model name.
    blob : np.ndarray
        Preprocessed input tensor.

    Returns
    -------
    list[np.ndarray]
        List of output tensors from Triton.
    """
    try:
        import tritonclient.grpc as grpcclient
    except ImportError as exc:
        raise ImportError(
            "Install the Triton client: pip install tritonclient[grpc]"
        ) from exc

    client = grpcclient.InferenceServerClient(url=url)

    inputs = [grpcclient.InferInput("images", blob.shape, "FP32")]
    inputs[0].set_data_from_numpy(blob)

    outputs = [grpcclient.InferRequestedOutput("output0")]

    response = client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
    return [response.as_numpy("output0")]


def main() -> None:
    """CLI entry point for Triton inference test."""
    parser = argparse.ArgumentParser(description="Test Triton player_detector endpoint")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--url", default="localhost:8001", help="Triton gRPC URL")
    parser.add_argument("--model", default="player_detector", help="Model name")
    parser.add_argument("--size", type=int, default=640, help="Input size")
    args = parser.parse_args()

    blob = preprocess(args.image, args.size)
    logger.info("Input tensor shape: %s", blob.shape)

    outputs = infer(args.url, args.model, blob)
    for i, out in enumerate(outputs):
        logger.info("Output[%d] shape: %s  dtype: %s", i, out.shape, out.dtype)


if __name__ == "__main__":
    main()
