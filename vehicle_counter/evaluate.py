"""
evaluate.py  –  Evaluation against a ground-truth annotation file.

Ground-truth format (CSV):
    frame,track_id,x1,y1,x2,y2,type
    0,1,120,300,180,360,car
    ...

Usage:
    python evaluate.py --gt annotations.csv --pred predictions.csv
    python evaluate.py --gt annotations.csv --video video.mp4 --run_first
"""

import argparse
import csv
import numpy as np


def load_csv(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (int(v) if k in ('frame','track_id','x1','y1','x2','y2')
                             else v) for k, v in row.items()})
    return rows


def counting_accuracy(gt_rows, pred_count: int) -> dict:
    """Compare total count."""
    gt_ids = {r['track_id'] for r in gt_rows}
    gt_count = len(gt_ids)
    abs_err  = abs(pred_count - gt_count)
    pct_err  = abs_err / max(gt_count, 1) * 100
    return {
        "gt_count":   gt_count,
        "pred_count": pred_count,
        "abs_error":  abs_err,
        "pct_error":  round(pct_err, 2),
    }


def classification_accuracy(gt_rows, pred_rows) -> dict:
    """Per-type precision/recall using track_id matching."""
    gt_map   = {r['track_id']: r['type'] for r in gt_rows}
    pred_map = {}
    for r in pred_rows:
        tid = r.get('track_id', -1)
        if tid in gt_map:
            pred_map[tid] = r.get('type', 'unknown')

    classes = ['bike', 'car', 'truck']
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}

    for tid, gt_type in gt_map.items():
        pred_type = pred_map.get(tid, 'unknown')
        if pred_type == gt_type:
            tp[gt_type] = tp.get(gt_type, 0) + 1
        else:
            fn[gt_type] = fn.get(gt_type, 0) + 1
            if pred_type in classes:
                fp[pred_type] = fp.get(pred_type, 0) + 1

    results = {}
    for c in classes:
        prec = tp[c] / max(tp[c] + fp[c], 1)
        rec  = tp[c] / max(tp[c] + fn[c], 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-6)
        results[c] = {"precision": round(prec,3),
                      "recall":    round(rec, 3),
                      "f1":        round(f1,  3)}

    overall_tp = sum(tp.values())
    overall    = overall_tp / max(sum(tp.values()) + sum(fn.values()), 1)
    results['overall_accuracy'] = round(overall, 3)
    return results


def print_report(count_res, cls_res):
    print("\n" + "="*50)
    print("EVALUATION REPORT")
    print("="*50)
    print("\n-- Counting Accuracy --")
    for k, v in count_res.items():
        print(f"  {k:<15}: {v}")

    if cls_res:
        print("\n-- Classification Accuracy --")
        for cls, metrics in cls_res.items():
            if isinstance(metrics, dict):
                print(f"  {cls:<10}: P={metrics['precision']:.3f}  "
                      f"R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}")
            else:
                print(f"  {cls:<10}: {metrics:.3f}")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt",   required=True, help="Ground-truth CSV")
    p.add_argument("--pred", default=None,  help="Predictions CSV")
    p.add_argument("--pred_count", type=int, default=None,
                   help="Override: just supply the predicted total count")
    args = p.parse_args()

    gt_rows = load_csv(args.gt)
    pred_rows = load_csv(args.pred) if args.pred else []
    pred_count = args.pred_count if args.pred_count else len({r.get('track_id') for r in pred_rows})

    count_res = counting_accuracy(gt_rows, pred_count)
    cls_res   = classification_accuracy(gt_rows, pred_rows) if pred_rows else {}
    print_report(count_res, cls_res)


if __name__ == "__main__":
    main()
