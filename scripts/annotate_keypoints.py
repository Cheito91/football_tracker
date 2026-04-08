"""
Interactive keypoint annotator.

Opens the first frame of a video and lets you click on field landmarks
to build a keypoints YAML file for manual homography mode.

Usage
-----
::

    python scripts/annotate_keypoints.py \\
        --video  data/videos/match.mp4 \\
        --output assets/keypoints.yaml

Controls
--------
* **Left-click** – place the next keypoint in the sequence.
* **r** – redo last point.
* **s** – save YAML and exit.
* **q** – quit without saving.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

# Ordered list of keypoints to annotate (must match pitch_template names)
KEYPOINT_NAMES = [
    "corner_tl",
    "corner_tr",
    "corner_br",
    "corner_bl",
    "midfield_top",
    "midfield_bot",
    "endzone_left_top",
    "endzone_left_bot",
    "endzone_right_top",
    "endzone_right_bot",
]


def annotate(video_path: str, output_yaml: str) -> None:
    """Run the interactive annotation session.

    Parameters
    ----------
    video_path : str
        Path to the source video.
    output_yaml : str
        Destination YAML file path.
    """
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise FileNotFoundError(f"Could not read frame from: {video_path}")

    display = frame.copy()
    points: dict[str, list[float]] = {}
    idx = 0

    def on_click(event, x, y, flags, param):
        nonlocal idx, display
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(KEYPOINT_NAMES):
            name = KEYPOINT_NAMES[idx]
            points[name] = [float(x), float(y)]
            cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                display, name, (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
            idx += 1

    cv2.namedWindow("Annotate", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotate", on_click)

    print(f"Click the following keypoints in order:\n{KEYPOINT_NAMES}")

    while True:
        status = (
            f"Next: {KEYPOINT_NAMES[idx]}"
            if idx < len(KEYPOINT_NAMES)
            else "All done! Press 's' to save or 'q' to quit."
        )
        info_frame = display.copy()
        cv2.putText(
            info_frame, status, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2
        )
        cv2.imshow("Annotate", info_frame)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r") and points:
            last_name = list(points.keys())[-1]
            del points[last_name]
            idx -= 1
            display = frame.copy()
            for n, (px, py) in points.items():
                cv2.circle(display, (int(px), int(py)), 6, (0, 255, 0), -1)
                cv2.putText(display, n, (int(px) + 8, int(py) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        elif key == ord("s"):
            Path(output_yaml).parent.mkdir(parents=True, exist_ok=True)
            with open(output_yaml, "w") as fh:
                yaml.dump(points, fh, default_flow_style=True)
            print(f"Saved {len(points)} keypoints to {output_yaml}")
            break
        elif key == ord("q"):
            print("Quit without saving.")
            break

    cv2.destroyAllWindows()


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Interactive keypoint annotator")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="assets/keypoints.yaml")
    args = parser.parse_args()
    annotate(args.video, args.output)


if __name__ == "__main__":
    main()
