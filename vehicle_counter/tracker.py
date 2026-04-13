"""
tracker.py  –  Kalman-filter + IOU multi-object tracker.

Lightweight implementation inspired by SORT (Simple Online and Realtime
Tracking).  No deep appearance features — only bounding-box kinematics.

State vector per track: [cx, cy, s, r, vx, vy, vs]
  cx, cy = centroid
  s      = area (scale)
  r      = aspect ratio (fixed)
  vx, vy = velocity
  vs     = area velocity
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ── Kalman filter for one track ─────────────────────────────────────────────

class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        """bbox: [x1, y1, x2, y2]"""
        # State: [cx, cy, s, r, vx, vy, vs]
        self.kf = _make_kf()
        cx, cy, s, r = _bbox_to_z(bbox)
        self.kf['x'][:4] = np.array([[cx], [cy], [s], [r]])
        self.time_since_update = 0
        self.id  = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hits        = 1
        self.hit_streak  = 1
        self.age         = 1
        self.vtype       = "unknown"

    def predict(self):
        x = self.kf
        # x = F*x
        x['x'] = x['F'] @ x['x']
        x['P'] = x['F'] @ x['P'] @ x['F'].T + x['Q']
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _z_to_bbox(x['x'])

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        z = np.array(_bbox_to_z(bbox)).reshape(4, 1)
        x = self.kf
        # Innovation
        y = z - x['H'] @ x['x']
        S = x['H'] @ x['P'] @ x['H'].T + x['R']
        K = x['P'] @ x['H'].T @ np.linalg.inv(S)
        x['x'] = x['x'] + K @ y
        x['P'] = (np.eye(7) - K @ x['H']) @ x['P']

    def get_state(self):
        return _z_to_bbox(self.kf['x'])


def _make_kf():
    """Build Kalman matrices (constant-velocity model)."""
    dt = 1.0
    F = np.eye(7)
    for i in range(4):
        F[i, i + 3] = dt
    H = np.zeros((4, 7))
    H[:4, :4] = np.eye(4)
    Q = np.eye(7)
    Q[4:, 4:] *= 0.01
    R = np.eye(4)
    R[2:, 2:] *= 10.0
    P = np.eye(7)
    P[4:, 4:] *= 100.0
    return {'x': np.zeros((7, 1)), 'P': P, 'F': F, 'H': H, 'Q': Q, 'R': R}


def _bbox_to_z(bbox):
    x1, y1, x2, y2 = bbox[:4]
    w, h = x2 - x1, y2 - y1
    cx   = x1 + w / 2
    cy   = y1 + h / 2
    s    = w * h
    r    = w / max(float(h), 1e-6)
    return cx, cy, s, r


def _z_to_bbox(x):
    def _f(v):
        v = np.asarray(v).ravel()
        return float(v[0])
    cx, cy, s, r = _f(x[0]), _f(x[1]), _f(x[2]), _f(x[3])
    s = max(s, 1.0)
    r = max(r, 1e-6)
    w = np.sqrt(max(s * r, 1e-6))
    h = s / max(w, 1e-6)
    return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]


# ── IOU helper ───────────────────────────────────────────────────────────────

def _iou_batch(bb_test, bb_gt):
    """Compute IOU between two sets of boxes (Nx4 and Mx4)."""
    bb_gt = np.expand_dims(bb_gt, 0)   # (1, M, 4)
    bb_test = np.expand_dims(bb_test, 1)  # (N, 1, 4)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w   = np.maximum(0.0, xx2 - xx1)
    h   = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt   = (bb_gt[...,  2] - bb_gt[...,  0]) * (bb_gt[...,  3] - bb_gt[...,  1])
    union = area_test + area_gt - inter
    return inter / np.maximum(union, 1e-6)


def _associate(detections, trackers, iou_threshold):
    if len(trackers) == 0 or len(detections) == 0:
        return ([], list(range(len(detections))), list(range(len(trackers))))

    iou_matrix = _iou_batch(detections[:, :4], trackers)
    iou_matrix = np.nan_to_num(iou_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_indices = np.stack([row_ind, col_ind], axis=1)

    unmatched_det  = [d for d in range(len(detections))  if d not in row_ind]
    unmatched_trk  = [t for t in range(len(trackers))    if t not in col_ind]
    matched = [m for m in matched_indices if iou_matrix[m[0], m[1]] >= iou_threshold]
    unmatched_det += [m[0] for m in matched_indices if iou_matrix[m[0], m[1]] < iou_threshold]
    unmatched_trk += [m[1] for m in matched_indices if iou_matrix[m[0], m[1]] < iou_threshold]

    return matched, unmatched_det, unmatched_trk


# ── Public tracker class ─────────────────────────────────────────────────────

class KalmanIOUTracker:
    """
    Multi-object tracker combining Kalman prediction with IOU assignment.

    Parameters
    ----------
    max_age      : frames to keep a track alive without a detection match
    min_hits     : minimum matches before a track is considered confirmed
    iou_threshold: minimum IOU for a detection-to-track match
    """

    def __init__(self, max_age=8, min_hits=2, iou_threshold=0.25):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers      = []
        self.frame_count   = 0

    def update(self, detections: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        detections : np.ndarray, shape (N, 5) — [x1, y1, x2, y2, area]
                     or shape (0, 5) for empty frame.

        Returns
        -------
        np.ndarray, shape (M, 5) — [x1, y1, x2, y2, track_id]
                     for confirmed tracks only.
        """
        self.frame_count += 1

        # Predict
        predicted = np.array([t.predict() for t in self.trackers])  # (K, 4)

        # Associate
        matched, unmatched_det, unmatched_trk = _associate(
            detections, predicted, self.iou_threshold)

        # Update matched tracks
        for m in matched:
            self.trackers[m[1]].update(detections[m[0]])

        # Create new tracks
        for i in unmatched_det:
            self.trackers.append(KalmanBoxTracker(detections[i]))

        # Remove dead tracks
        results = []
        alive = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                alive.append(t)
                if t.hit_streak >= self.min_hits or self.frame_count <= self.min_hits:
                    bbox = t.get_state()
                    results.append(bbox + [t.id])
        self.trackers = alive

        if results:
            return np.array(results)
        return np.empty((0, 5))
