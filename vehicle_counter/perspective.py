"""
perspective.py  –  Perspective correction map.

Converts image-plane coordinates into corrected bird's-eye coordinates so that
vehicles at different depths don't get over/under-counted due to scale
variation.

Key idea
--------
We fit a homography H from the user-supplied trapezoid (road region in the
camera view) to a canonical rectangle.  Any point (cx, cy) in image space is
then mapped to (cx', cy') in corrected space.  The counting line is also
defined in corrected space so that distance thresholds are consistent.
"""

import numpy as np
import cv2


class PerspectiveMapper:
    """
    Maps image coordinates → bird's-eye coordinates via a homography.

    Parameters
    ----------
    src_pts : np.ndarray, shape (4, 2)
        Four points in image space (top-left, top-right, bottom-right,
        bottom-left) defining the road trapezoid.
    dst_size : (int, int)
        Width, height of the canonical (bird's-eye) view rectangle.
    """

    def __init__(self, src_pts: np.ndarray, dst_size=(400, 400)):
        self.dst_size = dst_size
        w, h = dst_size
        dst_pts = np.array([
            [0,     0    ],
            [w - 1, 0    ],
            [w - 1, h - 1],
            [0,     h - 1],
        ], dtype=np.float32)

        src_pts = src_pts.astype(np.float32)
        self.H, _  = cv2.findHomography(src_pts, dst_pts)
        self.H_inv, _ = cv2.findHomography(dst_pts, src_pts)

    def to_bev(self, pts: np.ndarray) -> np.ndarray:
        """
        Map Nx2 image points → Nx2 bird's-eye points.

        Parameters
        ----------
        pts : np.ndarray, shape (N, 2)

        Returns
        -------
        np.ndarray, shape (N, 2)
        """
        if pts.ndim == 1:
            pts = pts[np.newaxis, :]
        pts_h = np.hstack([pts, np.ones((len(pts), 1))]).astype(np.float32)
        mapped = (self.H @ pts_h.T).T
        mapped /= mapped[:, 2:3]
        return mapped[:, :2]

    def to_image(self, pts: np.ndarray) -> np.ndarray:
        """Inverse: bird's-eye → image coordinates."""
        if pts.ndim == 1:
            pts = pts[np.newaxis, :]
        pts_h = np.hstack([pts, np.ones((len(pts), 1))]).astype(np.float32)
        mapped = (self.H_inv @ pts_h.T).T
        mapped /= mapped[:, 2:3]
        return mapped[:, :2]

    def scale_factor(self, cy: float, frame_height: float) -> float:
        """
        Approximate depth-based scale factor.

        Returns a number ≥ 1 that represents how much closer to the camera
        (top of image) vs the bottom a pixel is.  Used to weight bounding-box
        sizes for classification heuristics.

        Parameters
        ----------
        cy : float
            Y coordinate of the point in image space.
        frame_height : float
            Full frame height.

        Returns
        -------
        float  scale factor (bottom = 1.0, top ≈ several × larger)
        """
        # Linear approximation: objects at the top look smaller by ~3×
        relative_depth = 1.0 - (cy / frame_height)  # 0 = bottom, 1 = top
        return 1.0 + relative_depth * 2.5

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        """Return the full bird's-eye warped frame (for visualisation)."""
        w, h = self.dst_size
        return cv2.warpPerspective(frame, self.H, (w, h))
