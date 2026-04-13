"""
visualizer.py  –  Overlay drawing for the vehicle counter.
"""

from collections import Counter

import cv2
import numpy as np
from vehicle_counter.classifier import COLORS


class Visualizer:
    def __init__(self, line_y: int, src_pts: np.ndarray):
        self.line_y  = line_y
        self.src_pts = src_pts.astype(np.int32)

    def draw(self, frame, tracks, counter, classifier, fg_mask=None):
        h, w = frame.shape[:2]

        # ── counting line ──────────────────────────────────────────────────
        cv2.line(frame, (0, self.line_y), (w, self.line_y),
                 (0, 255, 255), 2)
        cv2.putText(frame, "COUNT LINE", (10, self.line_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        # ── perspective trapezoid ──────────────────────────────────────────
        pts = self.src_pts.reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (200, 100, 255), 1)

        # ── track boxes ───────────────────────────────────────────────────
        for trk in tracks:
            x1, y1, x2, y2, tid = (int(trk[0]), int(trk[1]),
                                    int(trk[2]), int(trk[3]), int(trk[4]))
            # ask classifier for last known label (majority-voted history)
            hist  = classifier._label_history.get(int(tid))
            vtype = Counter(hist).most_common(1)[0][0] if hist else "unknown"
            color = COLORS.get(vtype, (180, 180, 180))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"#{tid} {vtype}"
            cv2.putText(frame, label, (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            # centroid dot
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.circle(frame, (cx, cy), 3, color, -1)

        # ── count overlay (top-right) ─────────────────────────────────────
        counts = counter.get_counts()
        total  = counter.get_total()
        overlay_x = w - 200
        y_off = 30
        _box(frame, overlay_x - 10, 10, w - 5, 30 + len(counts) * 28 + 10)
        cv2.putText(frame, f"TOTAL: {total}", (overlay_x, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_off += 28
        for vtype, cnt in counts.items():
            color = COLORS.get(vtype, (180, 180, 180))
            cv2.putText(frame, f"  {vtype}: {cnt}", (overlay_x, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            y_off += 24

        # ── FG mask thumbnail (bottom-left) ───────────────────────────────
        if fg_mask is not None:
            thumb_h, thumb_w = h // 5, w // 5
            thumb = cv2.resize(fg_mask, (thumb_w, thumb_h))
            thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
            frame[h - thumb_h:h, 0:thumb_w] = thumb_bgr
            cv2.putText(frame, "FG mask", (4, h - thumb_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return frame


def _box(frame, x1, y1, x2, y2, alpha=0.45, color=(30, 30, 30)):
    """Semi-transparent rectangle."""
    sub = frame[y1:y2, x1:x2]
    if sub.size == 0:
        return
    rect = np.full_like(sub, color)
    cv2.addWeighted(rect, alpha, sub, 1 - alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub
