"""
Homography estimation from camera-frame keypoints to pitch template.

Two modes are supported
-----------------------
``auto``
    Uses OpenCV's white-line detection pipeline to automatically locate
    field markings and extract candidate keypoints.
``manual``
    Reads pixel coordinates from a YAML annotation file (useful when the
    camera angle or lens distortion defeats automatic detection).

The public interface is a single :class:`HomographyEstimator` class with
a ``compute`` method that returns a 3×3 perspective transform matrix **H**
such that::

    dst_pt = H @ src_pt   (homogeneous pixel coordinates)

where *src_pt* is a pixel in the camera frame and *dst_pt* is the
corresponding pixel in the pitch template image.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


class HomographyEstimator:
    """Compute and cache the homography from camera frame to pitch template.

    Parameters
    ----------
    template_keypoints_px : dict[str, tuple[int, int]]
        Template pixel coordinates for each named keypoint
        (obtained from ``PitchTemplate.world_to_pixel``).
    method : str
        ``'auto'`` or ``'manual'``.
    keypoints_yaml : Path | None
        Required when *method* is ``'manual'``.  The YAML file must map
        keypoint names to ``[u, v]`` camera pixel coordinates, for example::

            corner_tl: [120, 540]
            corner_tr: [1160, 540]
            ...
    ransac_reproj_thresh : float
        Maximum reprojection error (pixels) for RANSAC inliers.
    """

    def __init__(
        self,
        template_keypoints_px: dict[str, tuple[int, int]],
        method: str = "auto",
        keypoints_yaml: Path | None = None,
        ransac_reproj_thresh: float = 5.0,
        refine_every: int = 60,
    ) -> None:
        self.template_kps = template_keypoints_px
        self.method = method
        self.keypoints_yaml = keypoints_yaml
        self.ransac_thresh = ransac_reproj_thresh
        self.refine_every = refine_every  # re-estimate every N frames (0 = never)
        self._H: np.ndarray | None = None
        self._frame_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def matrix(self) -> np.ndarray | None:
        """Cached homography matrix (None until :meth:`compute` is called)."""
        return self._H

    def compute(self, frame: np.ndarray) -> np.ndarray | None:
        """Estimate the homography for *frame*.

        In ``auto`` mode the method is called every frame until a valid
        homography is found; once found it is cached and reused.

        Parameters
        ----------
        frame : np.ndarray
            BGR camera frame used for automatic keypoint extraction.
            Ignored when *method* is ``'manual'``.

        Returns
        -------
        np.ndarray | None
            3×3 homography matrix, or ``None`` if estimation failed.
        """
        self._frame_count += 1

        # Return cached H immediately except when it's time to refine.
        if self._H is not None:
            if self.method == "manual":
                return self._H
            if self.refine_every <= 0 or (self._frame_count % self.refine_every) != 0:
                return self._H

        if self.method == "manual":
            src_pts, dst_pts = self._load_manual_keypoints()
        else:
            src_pts, dst_pts = self._detect_auto_keypoints(frame)

        if src_pts is None or len(src_pts) < 4:
            return None

        H, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            self.ransac_thresh,
        )
        if H is None:
            return None

        # Reject degenerate matrices (near-zero determinant)
        if abs(np.linalg.det(H)) < 1e-6:
            return None

        inliers = int(mask.sum()) if mask is not None else 0
        if inliers < 4:
            return self._H  # keep previous if refinement failed

        # Smooth update: blend with previous H if already initialised
        if self._H is not None:
            alpha = 0.15  # weight of new estimate
            self._H = (1.0 - alpha) * self._H + alpha * H
        else:
            self._H = H
        return self._H

    def project_point(self, x: float, y: float) -> tuple[float, float] | None:
        """Project a single camera pixel to template pixel coordinates.

        Parameters
        ----------
        x : float
            Horizontal camera pixel.
        y : float
            Vertical camera pixel.

        Returns
        -------
        tuple[float, float] | None
            (tx, ty) in template pixel space, or ``None`` if no homography
            has been computed yet.
        """
        if self._H is None:
            return None
        pt = np.array([[[x, y]]], dtype=np.float32)
        result = cv2.perspectiveTransform(pt, self._H)
        return float(result[0, 0, 0]), float(result[0, 0, 1])

    def project_points(self, points: np.ndarray) -> np.ndarray | None:
        """Batch-project camera pixels to template pixel coordinates.

        Parameters
        ----------
        points : np.ndarray
            Array of shape (N, 2) with (x, y) camera pixel pairs.

        Returns
        -------
        np.ndarray | None
            Array of shape (N, 2) in template pixel space, or ``None``.
        """
        if self._H is None:
            return None
        pts = points.astype(np.float32).reshape(-1, 1, 2)
        result = cv2.perspectiveTransform(pts, self._H)
        return result.reshape(-1, 2)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_manual_keypoints(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load camera-frame keypoints from the YAML annotation file.

        Returns
        -------
        src_pts : np.ndarray | None
            Camera pixel coords, shape (N, 1, 2).
        dst_pts : np.ndarray | None
            Template pixel coords, shape (N, 1, 2).
        """
        if self.keypoints_yaml is None or not self.keypoints_yaml.exists():
            raise FileNotFoundError(
                "Manual mode requires a valid 'keypoints_yaml' path. "
                f"Got: {self.keypoints_yaml}"
            )

        with open(self.keypoints_yaml) as fh:
            data: dict[str, list[float]] = yaml.safe_load(fh)

        src_list, dst_list = [], []
        for name, uv in data.items():
            if name not in self.template_kps:
                continue
            src_list.append(uv[:2])
            dst_list.append(list(self.template_kps[name]))

        if len(src_list) < 4:
            return None, None

        src_pts = np.array(src_list, dtype=np.float32).reshape(-1, 1, 2)
        dst_pts = np.array(dst_list, dtype=np.float32).reshape(-1, 1, 2)
        return src_pts, dst_pts

    def _detect_auto_keypoints(
        self, frame: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Automatically detect the field boundary via sideline analysis.

        Strategy
        --------
        The camera is mounted to the side of the field, so the two long
        **sidelines** (top and bottom bands) are the most reliably detected
        white lines.  There are rarely long vertical lines in camera space
        because perspective foreshortens them.

        1. Extract bright (white) pixels with a dual HSV mask.
        2. Run Hough lines, keep only near-horizontal segments longer than
           15 % of the frame width (sidelines are always the longest lines).
        3. Cluster those segments into a **top-band** and a **bottom-band**
           by fitting a robust median line to each cluster.
        4. Use RANSAC-grade filtering: a single line per band is fit by
           minimising the median absolute y-residual.
        5. Determine the **left** and **right** x-limits of the field from
           the horizontal extent of both bands combined.
        6. Compute the 4 corners as the intersections of
           (top_line, left_x), (top_line, right_x),
           (bottom_line, right_x), (bottom_line, left_x).
        7. As an optional refinement, if orange corner cones are visible,
           snap the nearest corner to each cone centroid.

        Parameters
        ----------
        frame : np.ndarray
            BGR camera frame.

        Returns
        -------
        src_pts : np.ndarray | None
        dst_pts : np.ndarray | None
        """
        h_frame, w_frame = frame.shape[:2]

        # ── Step 1: isolate white field markings ─────────────────────────
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_strict = cv2.inRange(hsv, (0,  0, 190), (180, 45, 255))
        white_loose  = cv2.inRange(hsv, (0,  0, 155), (180, 65, 255))
        white_mask   = cv2.bitwise_or(white_strict, white_loose)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        masked  = cv2.bitwise_and(gray, gray, mask=white_mask)
        blurred = cv2.GaussianBlur(masked, (5, 5), 0)
        edges   = cv2.Canny(blurred, 30, 100)

        # ── Step 2: Hough lines – only long near-horizontal segments ─────
        # minLineLength = 15 % of frame width keeps only real sidelines.
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=50,
            minLineLength=int(w_frame * 0.15),
            maxLineGap=60,
        )
        if lines is None or len(lines) < 2:
            return None, None

        lines = lines[:, 0]  # (N, 4)

        # Keep only near-horizontal lines (angle < 35° from horizontal)
        horiz = []
        for x1, y1, x2, y2 in lines:
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 35 or angle > 145:
                length = float(np.hypot(x2 - x1, y2 - y1))
                yc = (y1 + y2) / 2.0
                # Discard segments too close to the frame border (±5 % of height)
                border = h_frame * 0.05
                if border < yc < h_frame - border:
                    horiz.append((x1, y1, x2, y2, length, yc))

        if len(horiz) < 2:
            return None, None

        # ── Step 3: cluster into top-band and bottom-band ────────────────
        # We look for the split that maximises the product of combined line
        # length × y-separation, but require the two bands to be well apart.
        #
        # In typical flag-football side-view footage the two sidelines span
        # at least 35 % of the frame height (they cover most of the image).
        # Interior field markings are closer together.  We enforce this
        # minimum separation as a hard constraint, then maximise the score.
        #
        # Additionally, we use the green-field extent (grass colour) to
        # estimate where the real pitch boundaries are and set a tighter
        # min-separation if the grass region is tall enough.
        horiz.sort(key=lambda s: s[5])

        # Estimate grass vertical extent to anchor the minimum separation
        hsv_for_grass = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass_mask = cv2.inRange(hsv_for_grass, (35, 30, 40), (85, 255, 220))
        col_sum = grass_mask.sum(axis=1)
        green_rows = np.where(col_sum > w_frame * 0.25 * 255)[0]
        if len(green_rows) >= 2:
            grass_top = int(green_rows[0])
            grass_bot = int(green_rows[-1])
            grass_span = grass_bot - grass_top
            # Sidelines span at least 80 % of the grass region
            min_sep = max(h_frame * 0.30, grass_span * 0.50)
        else:
            min_sep = h_frame * 0.35

        best_split = -1
        best_score = -1.0
        for split_idx in range(1, len(horiz)):
            cand_top = horiz[:split_idx]
            cand_bot = horiz[split_idx:]
            y_top = np.mean([s[5] for s in cand_top])
            y_bot = np.mean([s[5] for s in cand_bot])
            sep = y_bot - y_top
            if sep < min_sep:
                continue
            len_top = sum(s[4] for s in cand_top)
            len_bot = sum(s[4] for s in cand_bot)
            # Weight score so both bands need reasonable length
            score = min(len_top, len_bot) * sep
            if score > best_score:
                best_score = score
                best_split = split_idx

        if best_split < 0:
            return None, None

        top_segs    = horiz[:best_split]
        bottom_segs = horiz[best_split:]

        if not top_segs or not bottom_segs:
            return None, None

        # ── Step 4: fit one representative line per band (robust median) ──
        def fit_line_to_segments(
            segs: list,
        ) -> tuple[float, float] | None:
            """Weighted least-squares line y = a*x + b, weighted by length."""
            pts_x, pts_y, weights = [], [], []
            for x1, y1, x2, y2, length, _ in segs:
                pts_x.extend([x1, x2])
                pts_y.extend([y1, y2])
                weights.extend([length, length])
            pts_x = np.array(pts_x, dtype=np.float64)
            pts_y = np.array(pts_y, dtype=np.float64)
            weights = np.array(weights, dtype=np.float64)
            W = np.diag(weights)
            A = np.column_stack([pts_x, np.ones_like(pts_x)])
            try:
                AW = A.T @ W @ A
                bW = A.T @ W @ pts_y
                coeffs = np.linalg.solve(AW, bW)
                return float(coeffs[0]), float(coeffs[1])  # (slope, intercept)
            except np.linalg.LinAlgError:
                return None

        top_line    = fit_line_to_segments(top_segs)
        bottom_line = fit_line_to_segments(bottom_segs)

        if top_line is None or bottom_line is None:
            return None, None

        a_top, b_top       = top_line      # y_top    = a_top    * x + b_top
        a_bot, b_bot       = bottom_line   # y_bottom = a_bot    * x + b_bot

        # ── Step 5: determine left / right field boundaries ───────────────
        # The leftmost x and rightmost x across all sideline segments define
        # the horizontal extent of the visible field.
        all_xs = []
        for x1, y1, x2, y2, _, _ in top_segs + bottom_segs:
            all_xs.extend([x1, x2])
        all_xs = np.array(all_xs)

        # Use 5th / 95th percentile to avoid outlier endpoints
        x_left  = float(np.percentile(all_xs, 3))
        x_right = float(np.percentile(all_xs, 97))

        # Sanity: need at least 30 % of the frame width
        if (x_right - x_left) < 0.30 * w_frame:
            return None, None

        # ── Step 6: compute 4 corners ─────────────────────────────────────
        # Evaluate each fitted line at x_left and x_right.
        def y_at(a: float, b: float, x: float) -> float:
            return a * x + b

        tl = (x_left,  y_at(a_top, b_top, x_left))
        tr = (x_right, y_at(a_top, b_top, x_right))
        br = (x_right, y_at(a_bot, b_bot, x_right))
        bl = (x_left,  y_at(a_bot, b_bot, x_left))

        # Sanity: corners must be inside (or very near) the frame
        margin = max(h_frame, w_frame) * 0.30
        for cx, cy in [tl, tr, br, bl]:
            if not (-margin < cx < w_frame + margin and
                    -margin < cy < h_frame + margin):
                return None, None

        # top corners must be above bottom corners
        if tl[1] >= bl[1] or tr[1] >= br[1]:
            return None, None

        # ── Step 7: optional cone snap ────────────────────────────────────
        # If orange cones are visible near the expected corners, snap to them
        # for sub-pixel accuracy.
        corners = [list(tl), list(tr), list(br), list(bl)]
        cone_pts = self._detect_orange_cones(frame)
        if cone_pts:
            snap_radius = max(h_frame, w_frame) * 0.12
            for i, corner in enumerate(corners):
                for cx, cy in cone_pts:
                    dist = np.hypot(cx - corner[0], cy - corner[1])
                    if dist < snap_radius:
                        corners[i] = [cx, cy]
                        break

        # ── Step 8: map to template corners ──────────────────────────────
        dst_names = ["corner_tl", "corner_tr", "corner_br", "corner_bl"]
        dst_corners = np.array(
            [self.template_kps[n] for n in dst_names if n in self.template_kps],
            dtype=np.float32,
        )
        if len(dst_corners) != 4:
            return None, None

        src_pts = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
        dst_pts = dst_corners.reshape(-1, 1, 2)
        return src_pts, dst_pts

    @staticmethod
    def _detect_orange_cones(
        frame: np.ndarray,
    ) -> list[tuple[float, float]]:
        """Detect orange corner cones via HSV colour segmentation.

        Parameters
        ----------
        frame : np.ndarray
            BGR camera frame.

        Returns
        -------
        list[tuple[float, float]]
            Centroid (x, y) of each detected cone blob, sorted by area
            (largest first).
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        orange1 = cv2.inRange(hsv, (5,  130, 100), (22, 255, 255))
        orange2 = cv2.inRange(hsv, (0,  160, 100), ( 6, 255, 255))
        mask    = cv2.bitwise_or(orange1, orange2)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        blobs = []
        for c in contours:
            area = cv2.contourArea(c)
            if 30 < area < 8000:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    blobs.append(
                        (M["m10"] / M["m00"], M["m01"] / M["m00"], area)
                    )
        blobs.sort(key=lambda b: b[2], reverse=True)
        return [(b[0], b[1]) for b in blobs]

