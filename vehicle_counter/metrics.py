"""
metrics.py  –  Per-frame metrics logger.

Records frame index, timestamp, active track count, and cumulative vehicle
count.  Saves to CSV.  Also computes per-minute throughput for reporting.
"""

import csv
import time
import numpy as np


class MetricsLogger:
    def __init__(self, fps: float = 25.0):
        self.fps       = fps
        self.records   = []   # list of dicts
        self._t_start  = time.time()

    def update(self, frame_idx: int, n_tracks: int, cumulative_count: int):
        timestamp_sec = frame_idx / max(self.fps, 1.0)
        self.records.append({
            "frame":      frame_idx,
            "time_sec":   round(timestamp_sec, 3),
            "tracks":     n_tracks,
            "cumulative": cumulative_count,
        })

    def save(self, path: str = "metrics.csv"):
        if not self.records:
            return
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.records[0].keys())
            writer.writeheader()
            writer.writerows(self.records)

    def per_minute_throughput(self) -> list:
        """Return list of (minute_bucket, count) tuples."""
        if not self.records:
            return []
        buckets = {}
        prev_count = 0
        for r in self.records:
            minute = int(r["time_sec"] // 60)
            if minute not in buckets:
                buckets[minute] = 0
            delta = r["cumulative"] - prev_count
            if delta > 0:
                buckets[minute] += delta
            prev_count = r["cumulative"]
        return sorted(buckets.items())

    def summary(self) -> dict:
        if not self.records:
            return {}
        total_frames = len(self.records)
        elapsed_real = time.time() - self._t_start
        avg_tracks   = float(np.mean([r["tracks"] for r in self.records]))
        final_count  = self.records[-1]["cumulative"]
        throughput   = self.per_minute_throughput()
        return {
            "total_frames":      total_frames,
            "elapsed_real_sec":  round(elapsed_real, 1),
            "fps_processing":    round(total_frames / max(elapsed_real, 1), 2),
            "avg_active_tracks": round(avg_tracks, 2),
            "total_vehicles":    final_count,
            "per_minute":        throughput,
        }
