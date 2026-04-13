"""
prepare_detrac.py
=================
Download, extract, parse annotations, and prepare the UA-DETRAC dataset
for both CNN classifier training (crop extraction) and counter evaluation
(ground-truth CSV generation).

UA-DETRAC structure after download
-----------------------------------
    DETRAC-train-data/
        MVI_20011/  MVI_20012/  ...   ← sequence folders, each has *.jpg frames
    DETRAC-Train-Annotations-XML/
        MVI_20011.xml  MVI_20012.xml  ...

XML annotation schema (per frame)
-----------------------------------
    <sequence name="MVI_20011">
      <frame density="..." num="1">
        <target_list>
          <target id="1">
            <box left="..." top="..." width="..." height="..."/>
            <attribute vehicle_type="car" .../>
          </target>
        </target_list>
      </frame>
    </sequence>

Vehicle types in UA-DETRAC: car, bus, van, others
We remap:
    car    → car
    van    → van
    bus    → truck
    others → truck  (large vehicles)

Usage
-----
    # Full pipeline (download + prepare):
    python data/prepare_detrac.py --out data/detrac_prepared

    # Skip download if archives already present:
    python data/prepare_detrac.py --out data/detrac_prepared --skip_download

    # Limit to N sequences (faster for testing):
    python data/prepare_detrac.py --out data/detrac_prepared --max_seqs 5

Outputs
-------
    data/detrac_prepared/
        crops/
            train/  val/  test/
                car/  van/  truck/      ← for CNN classifier training
        gt_csv/
            MVI_20011.csv  ...          ← ground-truth for counter evaluation
        stats.json
"""

import argparse
import csv
import json
import os
import random
import shutil
import sys
import zipfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

# ── Download URLs ─────────────────────────────────────────────────────────────
URLS = {
    "train_images": (
        "https://detrac-db.rit.albany.edu/Data/DETRAC-train-data.zip",
        "DETRAC-train-data.zip",
        "~1.5 GB",
    ),
    "train_annots": (
        "https://detrac-db.rit.albany.edu/Data/DETRAC-Train-Annotations-XML.zip",
        "DETRAC-Train-Annotations-XML.zip",
        "~9 MB",
    ),
    "test_images": (
        "https://detrac-db.rit.albany.edu/Data/DETRAC-test-data.zip",
        "DETRAC-test-data.zip",
        "~1.0 GB",
    ),
}

# Note: UA-DETRAC requires free registration at detrac-db.rit.albany.edu
# After registering, the download links above become active for your IP.

# ── Class remapping ───────────────────────────────────────────────────────────
DETRAC_CLASS_MAP = {
    "car":    "car",
    "van":    "van",
    "bus":    "truck",
    "others": "truck",
}

SPLITS     = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED       = 42
MIN_CROP_W = 20   # discard crops smaller than this (pixels)
MIN_CROP_H = 20


# ── Download helpers ──────────────────────────────────────────────────────────

def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
    print(f"\r  {pct:5.1f}%  {downloaded/1e6:.1f} MB", end="", flush=True)


def download_file(url, dest_path, label=""):
    if dest_path.exists():
        print(f"  [skip] Already downloaded: {dest_path.name}")
        return
    print(f"\n[Download] {label}")
    print(f"  URL : {url}")
    print(f"  Dest: {dest_path}")
    print()
    print("  NOTE: UA-DETRAC requires free registration.")
    print("  If download fails (403/redirect), register at:")
    print("  https://detrac-db.rit.albany.edu/")
    print("  Then download manually and place at the dest path above.")
    print()
    try:
        urllib.request.urlretrieve(url, dest_path, reporthook=_progress)
        print()
    except Exception as e:
        print(f"\n  [WARN] Download failed: {e}")
        print("  Manual download required. See instructions above.")


def extract_zip(zip_path: Path, out_dir: Path, label=""):
    flag = out_dir / f".extracted_{zip_path.stem}"
    if flag.exists():
        print(f"  [skip] Already extracted: {zip_path.name}")
        return
    if not zip_path.exists():
        print(f"  [WARN] Archive not found: {zip_path} — skipping extraction")
        return
    print(f"[Extract] {zip_path.name} → {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for i, name in enumerate(names):
            zf.extract(name, out_dir)
            if i % 5000 == 0:
                print(f"  {i}/{len(names)}", end="\r")
    print()
    flag.touch()
    print(f"  Done: {len(names)} files")


# ── Annotation parsing ────────────────────────────────────────────────────────

def parse_xml_annotations(xml_path: Path) -> dict:
    """
    Parse a UA-DETRAC XML annotation file.

    Returns
    -------
    dict  {frame_num: [(track_id, x, y, w, h, vehicle_type), ...]}
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    frames = {}

    for frame_el in root.findall(".//frame"):
        frame_num = int(frame_el.get("num", 0))
        entries   = []
        for target in frame_el.findall(".//target"):
            tid   = int(target.get("id", 0))
            box   = target.find("box")
            attr  = target.find("attribute")
            if box is None:
                continue
            x = float(box.get("left",   0))
            y = float(box.get("top",    0))
            w = float(box.get("width",  0))
            h = float(box.get("height", 0))
            vtype = "car"
            if attr is not None:
                vtype = attr.get("vehicle_type", "car").lower()
            entries.append((tid, x, y, w, h, vtype))
        frames[frame_num] = entries

    return frames


# ── Ground-truth CSV writer ───────────────────────────────────────────────────

def write_gt_csv(seq_name: str, annotations: dict, out_path: Path):
    """
    Write a ground-truth CSV for the counter evaluator (evaluate.py).

    Format: frame,track_id,x1,y1,x2,y2,type
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "type"])
        for frame_num in sorted(annotations):
            for (tid, x, y, w, h, vtype) in annotations[frame_num]:
                mapped = DETRAC_CLASS_MAP.get(vtype, "truck")
                writer.writerow([
                    frame_num, tid,
                    int(x), int(y), int(x + w), int(y + h),
                    mapped,
                ])


# ── Crop extraction ───────────────────────────────────────────────────────────

def extract_crops(seq_name: str, frames_dir: Path, annotations: dict,
                  out_dir: Path, split: str, limit_per_class: int = 0):
    """
    For each annotated bounding box, crop the vehicle from the frame image
    and save to out_dir/split/class/seq_trackid_frame.jpg
    """
    try:
        import cv2
    except ImportError:
        print("[ERROR] opencv-python required for crop extraction.")
        sys.exit(1)

    counts = {"car": 0, "van": 0, "truck": 0}

    for frame_num, entries in sorted(annotations.items()):
        # UA-DETRAC frame naming: img{frame_num:05d}.jpg
        img_path = frames_dir / f"img{frame_num:05d}.jpg"
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        for (tid, x, y, w, h, vtype) in entries:
            mapped = DETRAC_CLASS_MAP.get(vtype, "truck")
            if limit_per_class and counts[mapped] >= limit_per_class:
                continue

            # Clamp to frame
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(iw, int(x + w))
            y2 = min(ih, int(y + h))
            if (x2 - x1) < MIN_CROP_W or (y2 - y1) < MIN_CROP_H:
                continue

            crop = img[y1:y2, x1:x2]
            dst  = out_dir / split / mapped
            dst.mkdir(parents=True, exist_ok=True)
            fname = f"{seq_name}_t{tid:04d}_f{frame_num:05d}.jpg"
            cv2.imwrite(str(dst / fname), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            counts[mapped] += 1

    return counts


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images",       default="/DATA/prajjwal/GaneshCV/DETRAC-train-data",
                    help="Path to pre-extracted DETRAC-train-data folder")
    ap.add_argument("--annots",       default="/DATA/prajjwal/GaneshCV/DETRAC-Train-Annotations-XML",
                    help="Path to pre-extracted DETRAC-Train-Annotations-XML folder")
    ap.add_argument("--out",          default="data/detrac_prepared",
                    help="Output directory")
    ap.add_argument("--max_seqs",     type=int, default=0,
                    help="Max sequences to process (0=all, use 5 for a quick test)")
    ap.add_argument("--crops_per_seq",type=int, default=500,
                    help="Max crops per class per sequence (0=all)")
    args = ap.parse_args()

    img_root   = Path(args.images)
    annot_root = Path(args.annots)
    out_dir    = Path(args.out)

    # ── Validate input directories ─────────────────────────────────────────
    if not img_root.is_dir():
        print(f"[ERROR] Images directory not found: {img_root}")
        sys.exit(1)
    if not annot_root.is_dir():
        print(f"[ERROR] Annotations directory not found: {annot_root}")
        sys.exit(1)

    print(f"\nImages    : {img_root}")
    print(f"Annotations: {annot_root}")

    # ── 4. Collect sequences ───────────────────────────────────────────────
    xml_files = sorted(annot_root.glob("MVI_*.xml"))
    if args.max_seqs:
        xml_files = xml_files[:args.max_seqs]
    print(f"\nSequences to process: {len(xml_files)}")

    # Assign sequences to splits
    random.seed(SEED)
    random.shuffle(xml_files)
    n      = len(xml_files)
    n_tr   = int(n * SPLITS["train"])
    n_val  = int(n * SPLITS["val"])
    seq_splits = (
        {f.stem: "train" for f in xml_files[:n_tr]} |
        {f.stem: "val"   for f in xml_files[n_tr:n_tr+n_val]} |
        {f.stem: "test"  for f in xml_files[n_tr+n_val:]}
    )

    # ── 5. Process each sequence ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: Extracting crops & GT CSVs")
    print("=" * 60)

    total_counts = {"train": {"car":0,"van":0,"truck":0},
                    "val":   {"car":0,"van":0,"truck":0},
                    "test":  {"car":0,"van":0,"truck":0}}

    for xml_path in xml_files:
        seq_name = xml_path.stem          # e.g. MVI_20011
        split    = seq_splits[seq_name]
        frames_dir = img_root / seq_name

        print(f"  {seq_name}  [{split}]", end="  ")

        # Parse XML
        try:
            annotations = parse_xml_annotations(xml_path)
        except Exception as e:
            print(f"WARN: parse error: {e}")
            continue

        # Write GT CSV
        gt_csv_path = out_dir / "gt_csv" / f"{seq_name}.csv"
        write_gt_csv(seq_name, annotations, gt_csv_path)

        # Extract crops
        if frames_dir.is_dir():
            counts = extract_crops(
                seq_name, frames_dir, annotations,
                out_dir / "crops", split,
                limit_per_class=args.crops_per_seq,
            )
            for cls, n in counts.items():
                total_counts[split][cls] += n
            print(f"car={counts['car']:4d}  van={counts['van']:4d}  truck={counts['truck']:4d}")
        else:
            print(f"[WARN] frames dir not found: {frames_dir}")

    # ── 6. Stats ───────────────────────────────────────────────────────────
    stats_path = out_dir / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(total_counts, f, indent=2)

    print("\n" + "=" * 60)
    print("DETRAC PREPARATION COMPLETE")
    print("=" * 60)
    print(json.dumps(total_counts, indent=2))
    print(f"\nCrops saved to    : {out_dir}/crops/")
    print(f"GT CSVs saved to  : {out_dir}/gt_csv/")
    print(f"Stats saved to    : {stats_path}")
    print("\nNext steps:")
    print(f"  # Train classifier on DETRAC crops:")
    print(f"  python train_classifier.py --data {out_dir}/crops")
    print(f"")
    print(f"  # Evaluate counter on a sequence:")
    print(f"  python main.py --video {img_root}/MVI_20011/")
    print(f"  python evaluate.py --gt {out_dir}/gt_csv/MVI_20011.csv --pred predictions.csv")


if __name__ == "__main__":
    main()
