"""
plot_metrics.py  –  Generate a metrics summary chart as PNG using OpenCV drawing
(no matplotlib dependency required).
"""
import csv
import cv2
import numpy as np
import os


def load_metrics(csv_path):
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append({
                'frame':      int(r['frame']),
                'time_sec':   float(r['time_sec']),
                'tracks':     int(r['tracks']),
                'cumulative': int(r['cumulative']),
            })
    return rows


def draw_chart(rows, output_path, width=960, height=540):
    img = np.full((height, width, 3), 30, dtype=np.uint8)

    # Layout
    pad_l, pad_r, pad_t, pad_b = 80, 30, 50, 60
    cw = width  - pad_l - pad_r
    ch = height - pad_t - pad_b

    times      = [r['time_sec']   for r in rows]
    tracks     = [r['tracks']     for r in rows]
    cumulative = [r['cumulative'] for r in rows]

    t_max  = max(times) or 1
    tr_max = max(tracks) or 1
    cu_max = max(cumulative) or 1
    y_max  = max(tr_max, cu_max)

    def tx(t):
        return pad_l + int(t / t_max * cw)

    def ty(v, vmax):
        return pad_t + ch - int(v / vmax * ch)

    # Grid lines
    for i in range(6):
        y = pad_t + int(i * ch / 5)
        cv2.line(img, (pad_l, y), (pad_l + cw, y), (60, 60, 60), 1)
        val = int(y_max * (5 - i) / 5)
        cv2.putText(img, str(val), (5, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    # X axis ticks
    n_ticks = 6
    for i in range(n_ticks + 1):
        t = t_max * i / n_ticks
        x = tx(t)
        cv2.line(img, (x, pad_t + ch), (x, pad_t + ch + 5), (160, 160, 160), 1)
        cv2.putText(img, f"{t:.0f}s", (x - 12, pad_t + ch + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

    # Axes
    cv2.line(img, (pad_l, pad_t), (pad_l, pad_t + ch), (200, 200, 200), 2)
    cv2.line(img, (pad_l, pad_t + ch), (pad_l + cw, pad_t + ch), (200, 200, 200), 2)

    # Plot cumulative count (green)
    pts_cu = [(tx(r['time_sec']), ty(r['cumulative'], y_max)) for r in rows]
    for i in range(1, len(pts_cu)):
        cv2.line(img, pts_cu[i-1], pts_cu[i], (80, 220, 80), 2)

    # Plot active tracks (cyan)
    pts_tr = [(tx(r['time_sec']), ty(r['tracks'], y_max)) for r in rows]
    for i in range(1, len(pts_tr)):
        cv2.line(img, pts_tr[i-1], pts_tr[i], (0, 200, 255), 1)

    # Title
    cv2.putText(img, "Vehicle Counter – Metrics Summary", (pad_l, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Legend
    lx, ly = pad_l + cw - 230, pad_t + 20
    cv2.rectangle(img, (lx-8, ly-14), (lx + 225, ly + 44), (50, 50, 50), -1)
    cv2.rectangle(img, (lx-8, ly-14), (lx + 225, ly + 44), (100, 100, 100), 1)
    cv2.line(img, (lx, ly), (lx + 24, ly), (80, 220, 80), 2)
    cv2.putText(img, "Cumulative count", (lx + 30, ly + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 220, 80), 1)
    cv2.line(img, (lx, ly + 26), (lx + 24, ly + 26), (0, 200, 255), 2)
    cv2.putText(img, "Active tracks", (lx + 30, ly + 31),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

    # X label
    cv2.putText(img, "Time (seconds)", (pad_l + cw // 2 - 55, height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)

    # Stats box
    total = cumulative[-1] if cumulative else 0
    avg_tr = sum(tracks) / max(len(tracks), 1)
    sx, sy = pad_l + 20, pad_t + 20
    cv2.rectangle(img, (sx-6, sy-16), (sx + 220, sy + 58), (40, 40, 40), -1)
    cv2.rectangle(img, (sx-6, sy-16), (sx + 220, sy + 58), (100, 100, 100), 1)
    cv2.putText(img, f"Total vehicles: {total}", (sx, sy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 100), 1)
    cv2.putText(img, f"Avg active tracks: {avg_tr:.1f}", (sx, sy + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 100), 1)
    cv2.putText(img, f"Duration: {t_max:.1f}s  |  Frames: {len(rows)}", (sx, sy + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    cv2.imwrite(output_path, img)
    print(f"[Chart] Saved to {output_path}")


if __name__ == "__main__":
    rows = load_metrics('/tmp/metrics_demo.csv')
    draw_chart(rows, '/tmp/metrics_chart.png')
