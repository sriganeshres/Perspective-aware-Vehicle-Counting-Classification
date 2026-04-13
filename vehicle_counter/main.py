"""
Perspective-Aware Vehicle Counting & Classification
Main entry point — run on a video file or webcam.

Usage:
    python main.py --video path/to/video.mp4
    python main.py --video 0          # webcam
    python main.py --video path/to/video.mp4 --perspective_pts pts.json
    python main.py --demo              # synthetic demo (no video needed)
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from vehicle_counter.perspective import PerspectiveMapper
from vehicle_counter.tracker import KalmanIOUTracker
from vehicle_counter.classifier import VehicleClassifier
from vehicle_counter.counter import LineCounter
from vehicle_counter.visualizer import Visualizer
from vehicle_counter.metrics import MetricsLogger


def parse_args():
    p = argparse.ArgumentParser(description="Perspective-Aware Vehicle Counter")
    p.add_argument("--video", default=None, help="Path to video file or camera index")
    p.add_argument("--perspective_pts", default=None,
                   help="JSON file with 4 source points for perspective correction")
    p.add_argument("--count_line", default=0.55, type=float,
                   help="Fractional Y position of the counting line (0-1)")
    p.add_argument("--output", default="output.mp4", help="Output video path")
    p.add_argument("--display", action="store_true",
                   help="Show live video window (default: off)")
    p.add_argument("--demo", action="store_true", help="Run synthetic demo")
    p.add_argument("--model_path", default="models/vehicle_cnn_best.pt",
                   help="Path to trained CNN weights")
    p.add_argument("--min_hits", type=int, default=2,
                   help="Frames a track must be matched before it is confirmed (default 2)")
    p.add_argument("--max_age", type=int, default=10,
                   help="Frames to keep a track alive without a detection match (default 10)")
    p.add_argument("--min_area", type=int, default=5000,
                   help="Minimum contour area in px² to be treated as a vehicle (default 5000)")
    return p.parse_args()


def load_perspective_points(path, frame_shape):
    """Load perspective points from a JSON file, or return defaults."""
    if path and os.path.exists(path):
        with open(path) as f:
            pts = np.array(json.load(f), dtype=np.float32)
        print(f"[INFO] Loaded perspective points from {path}")
        return pts
    h, w = frame_shape[:2]
    return np.array([
        [w * 0.20, h * 0.40],
        [w * 0.80, h * 0.40],
        [w * 0.95, h * 0.95],
        [w * 0.05, h * 0.95],
    ], dtype=np.float32)


def run_demo():
    """Generate a synthetic video with moving rectangles and process it."""
    print("[DEMO] Generating synthetic traffic video ...")
    from vehicle_counter.demo_gen import generate_demo_video
    demo_path = "/tmp/demo_traffic.avi"
    generate_demo_video(demo_path, n_vehicles=30, fps=20, duration_sec=15)
    print(f"[DEMO] Saved to {demo_path}")
    return demo_path


def _nms(detections: list, iou_thresh: float = 0.3) -> list:
    """
    Non-maximum suppression on a list of [x1,y1,x2,y2,area] detections.
    Keeps the largest box when two boxes overlap more than iou_thresh.
    This prevents one vehicle's multiple contour fragments from becoming
    separate tracks.
    """
    if len(detections) < 2:
        return detections
    # Sort largest area first so we keep the encompassing box
    dets = sorted(detections, key=lambda d: d[4], reverse=True)
    keep = []
    suppressed = set()
    for i, di in enumerate(dets):
        if i in suppressed:
            continue
        keep.append(di)
        for j, dj in enumerate(dets):
            if j <= i or j in suppressed:
                continue
            xi1 = max(di[0], dj[0]); yi1 = max(di[1], dj[1])
            xi2 = min(di[2], dj[2]); yi2 = min(di[3], dj[3])
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            union = di[4] + dj[4] - inter
            if inter / max(union, 1e-6) > iou_thresh:
                suppressed.add(j)
    return keep


def process_video(args):
    # ---- open video ----
    if args.demo or args.video is None:
        video_path = run_demo()
    else:
        video_path = int(args.video) if args.video.isdigit() else args.video

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        sys.exit(1)

    fps     = cap.get(cv2.CAP_PROP_FPS) or 25
    width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video: {width}x{height} @ {fps:.1f} fps, {total} frames")

    # ---- read first frame for setup ----
    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Empty video.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ---- perspective points ----
    import torch as _torch
    _device = "cuda" if _torch.cuda.is_available() else "cpu"
    src_pts = load_perspective_points(args.perspective_pts, first_frame.shape)
    persp     = PerspectiveMapper(src_pts, dst_size=(400, 400))
    tracker   = KalmanIOUTracker(max_age=args.max_age, min_hits=args.min_hits,
                                 iou_threshold=0.25)
    classifier= VehicleClassifier(
        model_path=args.model_path if os.path.exists(args.model_path) else None,
        device=_device,
    )
    line_y    = int(height * args.count_line)
    counter   = LineCounter(line_y=line_y, perspective_mapper=persp)
    metrics   = MetricsLogger(fps=fps)

    # ---- output video writer ----
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    viz    = Visualizer(line_y=line_y, src_pts=src_pts)

    # ---- background subtractor ----
    # varThreshold=80 ignores minor lighting changes / shadows better than 50.
    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=300, varThreshold=80, detectShadows=True)

    # Pre-build an ROI mask from the perspective trapezoid so we only detect
    # vehicles inside the scene area (not sky, far background, or borders).
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [src_pts.astype(np.int32)], 255)

    # Morphological kernels scaled to 1080p footage.
    # Larger close kernel merges nearby vehicle fragments into one blob.
    kernel_open  = np.ones((7, 7),  np.uint8)
    kernel_close = np.ones((25, 25), np.uint8)

    frame_idx = 0
    t_start   = time.time()
    print("[INFO] Processing ... (press Q to quit)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Foreground mask
        fg_mask = bg_sub.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  kernel_open,  iterations=2)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel_close, iterations=3)
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        fg_mask = cv2.bitwise_and(fg_mask, roi_mask)   # restrict to ROI

        # 2. Bounding boxes from contours
        detections = []
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < args.min_area:   # tunable via --min_area
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(h, 1)
            if aspect > 5 or aspect < 0.15:  # implausible shapes
                continue
            detections.append([x, y, x + w, y + h, float(area)])

        # Merge overlapping detections — one vehicle often produces several
        # contours (body / roof / shadow). NMS collapses them into one box so
        # the tracker never creates multiple tracks for a single vehicle.
        detections = _nms(detections, iou_thresh=0.3)

        # 3. Track
        tracks = tracker.update(np.array(detections) if detections else np.empty((0, 5)))

        # 4. Classify + count
        for trk in tracks:
            x1, y1, x2, y2, tid = int(trk[0]), int(trk[1]), int(trk[2]), int(trk[3]), int(trk[4])
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            vtype = classifier.classify(crop, bbox_area=(x2-x1)*(y2-y1), track_id=tid)
            counter.update(tid, cx=(x1+x2)//2, cy=(y1+y2)//2, vtype=vtype,
                           y1=y1, y2=y2, frame_idx=frame_idx)

        # 5. Visualize
        vis_frame = viz.draw(frame.copy(), tracks, counter, classifier, fg_mask)

        # 6. Metrics
        metrics.update(frame_idx, len(tracks), counter.get_total())

        out.write(vis_frame)
        if args.display:
            cv2.imshow("Vehicle Counter", vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - t_start
            fps_proc = frame_idx / elapsed
            print(f"  Frame {frame_idx}/{total}  |  FPS: {fps_proc:.1f}  |  "
                  f"Counted: {counter.get_total()}")

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    fps_proc = frame_idx / elapsed

    print("\n" + "="*50)
    print("RESULTS")
    print("="*50)
    counts = counter.get_counts()
    for k, v in counts.items():
        print(f"  {k:10s}: {v}")
    print(f"  TOTAL     : {counter.get_total()}")
    print(f"\nProcessing speed: {fps_proc:.2f} fps")
    print(f"Output saved to : {args.output}")

    metrics.save("metrics.csv")
    print("Metrics saved to: metrics.csv")


if __name__ == "__main__":
    args = parse_args()
    process_video(args)
