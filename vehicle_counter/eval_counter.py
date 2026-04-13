"""
eval_counter.py
===============
Run the full counting pipeline on UA-DETRAC sequences and measure counting
accuracy + per-class F1 against the ground-truth CSVs produced by
prepare_detrac.py.

Usage
-----
    # Evaluate on all prepared sequences:
    python eval_counter.py \\
        --seqs  data/detrac_raw/DETRAC-train-data \\
        --gt    data/detrac_prepared/gt_csv \\
        --model models/vehicle_cnn_best.pt

    # Evaluate on a single sequence:
    python eval_counter.py \\
        --seqs  data/detrac_raw/DETRAC-train-data/MVI_20011 \\
        --gt    data/detrac_prepared/gt_csv \\
        --single MVI_20011

    # No CNN model (heuristic fallback):
    python eval_counter.py \\
        --seqs data/detrac_raw/DETRAC-train-data \\
        --gt   data/detrac_prepared/gt_csv

Outputs
-------
    results/
        per_sequence.csv   ← per-sequence counting MAPE + classification acc
        summary.txt        ← aggregate metrics
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from vehicle_counter.perspective import PerspectiveMapper
from vehicle_counter.tracker import KalmanIOUTracker
from vehicle_counter.classifier import VehicleClassifier
from vehicle_counter.counter import LineCounter
from vehicle_counter.evaluate import load_csv, counting_accuracy, classification_accuracy, print_report


# ── Run pipeline on a sequence directory ─────────────────────────────────────

def run_on_sequence(frames_dir: Path, gt_csv_path: Path,
                    model_path: str, count_line_frac: float = 0.55):
    """
    frames_dir : directory of img00001.jpg … img0NNNN.jpg
    gt_csv_path: ground-truth CSV (from prepare_detrac.py)
    """
    # Load frames sorted
    frame_files = sorted(frames_dir.glob("img*.jpg"))
    if not frame_files:
        frame_files = sorted(frames_dir.glob("*.jpg"))
    if not frame_files:
        return None, f"No frames found in {frames_dir}"

    # Read first frame for dimensions
    first = cv2.imread(str(frame_files[0]))
    if first is None:
        return None, "Cannot read first frame"
    height, width = first.shape[:2]

    # Default perspective (mid trapezoid — works for many DETRAC views)
    src_pts = np.array([
        [width * 0.15, height * 0.40],
        [width * 0.85, height * 0.40],
        [width * 0.98, height * 0.98],
        [width * 0.02, height * 0.98],
    ], dtype=np.float32)

    line_y     = int(height * count_line_frac)
    persp      = PerspectiveMapper(src_pts, dst_size=(400, 400))
    tracker    = KalmanIOUTracker(max_age=10, min_hits=2, iou_threshold=0.25)
    classifier = VehicleClassifier(model_path=model_path
                                   if model_path and os.path.exists(model_path)
                                   else None)
    counter    = LineCounter(line_y=line_y, perspective_mapper=persp)
    bg_sub     = cv2.createBackgroundSubtractorMOG2(
        history=300, varThreshold=50, detectShadows=True)

    # Per-frame predictions for classification eval
    pred_rows = []

    for frame_file in frame_files:
        frame = cv2.imread(str(frame_file))
        if frame is None:
            continue

        fg = bg_sub.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,
                              np.ones((5, 5), np.uint8), iterations=2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8), iterations=3)
        _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)

        detections = []
        for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(cnt)
            if area < 800:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            asp = w / max(h, 1)
            if asp > 5 or asp < 0.15:
                continue
            detections.append([x, y, x + w, y + h, float(area)])

        tracks = tracker.update(
            np.array(detections) if detections else np.empty((0, 5)))

        for trk in tracks:
            x1, y1, x2, y2, tid = (int(trk[0]), int(trk[1]),
                                    int(trk[2]), int(trk[3]), int(trk[4]))
            crop  = frame[max(0, y1):y2, max(0, x1):x2]
            vtype = classifier.classify(crop,
                                        bbox_area=(x2 - x1) * (y2 - y1),
                                        track_id=tid)
            counter.update(tid, cx=(x1 + x2) // 2,
                           cy=(y1 + y2) // 2, vtype=vtype)
            pred_rows.append({"track_id": tid, "type": vtype})

    # ── Evaluate ──
    gt_rows      = load_csv(gt_csv_path) if gt_csv_path.exists() else []
    pred_count   = counter.get_total()
    count_res    = counting_accuracy(gt_rows, pred_count) if gt_rows else {}
    cls_res      = classification_accuracy(gt_rows, pred_rows) if gt_rows else {}

    return {
        "pred_count":  pred_count,
        "count_res":   count_res,
        "cls_res":     cls_res,
        "by_type":     counter.get_counts(),
    }, None


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs",    required=True,
                    help="Path to DETRAC-train-data/ (all seqs) or a single seq dir")
    ap.add_argument("--gt",      required=True,
                    help="Path to gt_csv/ directory from prepare_detrac.py")
    ap.add_argument("--model",   default=None,
                    help="Path to vehicle_cnn_best.pt (optional)")
    ap.add_argument("--single",  default=None,
                    help="Evaluate only this sequence name (e.g. MVI_20011)")
    ap.add_argument("--line",    type=float, default=0.55,
                    help="Counting line fractional Y position")
    ap.add_argument("--out",     default="results")
    args = ap.parse_args()

    seqs_root = Path(args.seqs)
    gt_root   = Path(args.gt)
    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect sequences
    if args.single:
        seq_dirs = [seqs_root / args.single
                    if seqs_root.name != args.single
                    else seqs_root]
    elif seqs_root.name.startswith("MVI_"):
        seq_dirs = [seqs_root]
    else:
        seq_dirs = sorted([d for d in seqs_root.iterdir() if d.is_dir()])

    print(f"Sequences to evaluate: {len(seq_dirs)}")
    print(f"GT CSV root          : {gt_root}")
    print(f"Model                : {args.model or 'heuristic'}")
    print()

    results = []
    total_gt, total_pred = 0, 0
    all_pct_errors = []

    log_path = out_dir / "per_sequence.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence", "gt_count", "pred_count",
                         "abs_error", "pct_error",
                         "cls_overall_acc", "elapsed_s"])

        for seq_dir in seq_dirs:
            seq_name   = seq_dir.name
            gt_csv     = gt_root / f"{seq_name}.csv"
            t0         = time.time()
            result, err = run_on_sequence(seq_dir, gt_csv,
                                          args.model, args.line)
            elapsed = time.time() - t0

            if err:
                print(f"  {seq_name:15s}  ERROR: {err}")
                continue

            cr  = result["count_res"]
            clr = result["cls_res"]
            pct = cr.get("pct_error", 0)
            all_pct_errors.append(pct)
            total_gt   += cr.get("gt_count",   0)
            total_pred += cr.get("pred_count", 0)

            cls_acc = clr.get("overall_accuracy", "N/A")
            print(f"  {seq_name:15s}  gt={cr.get('gt_count','?'):4}  "
                  f"pred={cr.get('pred_count','?'):4}  "
                  f"err={pct:5.1f}%  cls={cls_acc}  {elapsed:.0f}s")

            writer.writerow([
                seq_name,
                cr.get("gt_count",   ""),
                cr.get("pred_count", ""),
                cr.get("abs_error",  ""),
                f"{pct:.2f}",
                cls_acc,
                f"{elapsed:.1f}",
            ])
            results.append(result)

    # ── Summary ───────────────────────────────────────────────────────────
    if all_pct_errors:
        mape = sum(all_pct_errors) / len(all_pct_errors)
        overall_pct = abs(total_gt - total_pred) / max(total_gt, 1) * 100
        summary = (
            f"{'='*50}\n"
            f"EVALUATION SUMMARY\n"
            f"{'='*50}\n"
            f"Sequences evaluated : {len(all_pct_errors)}\n"
            f"Total GT vehicles   : {total_gt}\n"
            f"Total predicted     : {total_pred}\n"
            f"Overall count error : {overall_pct:.2f}%\n"
            f"Mean MAPE           : {mape:.2f}%\n"
            f"Per-sequence CSV    : {log_path}\n"
        )
        print("\n" + summary)
        with open(out_dir / "summary.txt", "w") as f:
            f.write(summary)


if __name__ == "__main__":
    main()
