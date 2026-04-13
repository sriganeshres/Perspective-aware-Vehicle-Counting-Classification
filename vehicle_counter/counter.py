"""
counter.py  –  Perspective-corrected line crossing counter.

The counting line is defined at a fixed Y position in image space.
We use the perspective mapper to transform each track centroid to bird's-eye
coordinates.  The crossing is detected in BEV space, so vehicles at varying
depths are treated uniformly.

De-duplication: a track ID is only counted once (even if it oscillates around
the line due to tracking jitter).  A small deadband prevents double-counting.
"""

import numpy as np
from vehicle_counter.perspective import PerspectiveMapper


class LineCounter:
    """
    Count vehicles crossing a horizontal line.

    Parameters
    ----------
    line_y            : Y coordinate of the counting line in image space.
    perspective_mapper: PerspectiveMapper instance.
    deadband_px       : minimum BEV-space displacement before a crossing is
                        confirmed (prevents jitter double-counts).
    """

    def __init__(self, line_y: int, perspective_mapper: PerspectiveMapper,
                 deadband_px: float = 8.0,
                 cooldown_frames: int = 20,
                 cooldown_px: int = 400):
        """
        Parameters
        ----------
        cooldown_frames : after a vehicle is counted at position X, suppress
                          any other count within cooldown_px pixels for this
                          many frames.  Prevents truck cab + trailer (or any
                          other fragmented detection) from being double-counted.
        cooldown_px     : horizontal image-space radius of the cooldown zone.
        """
        self.line_y    = line_y
        self.mapper    = perspective_mapper
        self.deadband  = deadband_px
        self.cooldown_frames = cooldown_frames
        self.cooldown_px     = cooldown_px

        # Map the line_y to BEV y-coordinate (use centre x of BEV frame)
        bev_line_pt    = perspective_mapper.to_bev(
            np.array([[200.0, float(line_y)]]))
        self.bev_line_y = float(bev_line_pt[0, 1])

        # Per-track state
        self._prev_bev_y: dict[int, float] = {}   # last BEV y per track
        self._counted:    set[int]          = set()  # tracks already counted
        self._counts: dict[str, int] = {"car": 0, "truck": 0, "van": 0, "unknown": 0}
        # Recent counts: list of (frame_idx, cx) for cooldown checks
        self._recent_counts: list = []

    def update(self, track_id: int, cx: float, cy: float, vtype: str,
               y1: int = None, y2: int = None, frame_idx: int = 0):
        """
        Call once per confirmed track per frame.

        Parameters
        ----------
        track_id  : unique integer track ID
        cx, cy    : centroid in image space
        vtype     : vehicle type label
        y1, y2    : top/bottom of bounding box in image space (optional).
                    A fast vehicle whose bbox straddles the counting line is
                    counted even if its centroid never crossed in a prior frame.
        frame_idx : current frame number, used for spatial cooldown.
        """
        # Map centroid to BEV
        bev = self.mapper.to_bev(np.array([[cx, cy]]))[0]
        bev_y = float(bev[1])

        if track_id not in self._counted:
            crossed = False

            # ── Method 1: centroid crossed the line between two frames ──
            if track_id in self._prev_bev_y:
                prev_y = self._prev_bev_y[track_id]
                crossed = (
                    (prev_y < self.bev_line_y <= bev_y) or
                    (prev_y > self.bev_line_y >= bev_y)
                ) and abs(bev_y - prev_y) > self.deadband

            # ── Method 2: bbox straddles the line this frame ──
            # Only fires when we already have a prior position (not a brand-new
            # noise track appearing for the first time right at the line).
            if not crossed and y1 is not None and y2 is not None:
                if track_id in self._prev_bev_y:
                    crossed = (y1 < self.line_y < y2)

            if crossed:
                # ── Spatial+temporal cooldown ──────────────────────────────
                # Prune expired entries first
                self._recent_counts = [
                    (f, x) for f, x in self._recent_counts
                    if frame_idx - f < self.cooldown_frames
                ]
                # Check if a vehicle was already counted nearby very recently
                in_cooldown = any(
                    abs(cx - x) < self.cooldown_px
                    for _, x in self._recent_counts
                )
                if in_cooldown:
                    # Suppress: mark as counted so we stop checking,
                    # but don't increment the tally.
                    self._counted.add(track_id)
                else:
                    self._counts[vtype if vtype in self._counts else "unknown"] += 1
                    self._counted.add(track_id)
                    self._recent_counts.append((frame_idx, cx))

        self._prev_bev_y[track_id] = bev_y

        # Evict stale state (simple housekeeping every 1000 updates)
        if len(self._prev_bev_y) > 1000:
            for tid in list(self._counted):
                self._prev_bev_y.pop(tid, None)

    def get_counts(self) -> dict:
        return dict(self._counts)

    def get_total(self) -> int:
        return sum(self._counts.values())

    def reset(self):
        self._prev_bev_y.clear()
        self._counted.clear()
        for k in self._counts:
            self._counts[k] = 0
