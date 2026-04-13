"""
prepare_miotcd.py
=================
Download, extract, and prepare MIO-TCD Classification dataset for training.

MIO-TCD Classification contains ~648 000 labelled images across 11 classes.
We remap those 11 classes into our 3-class taxonomy:

    car    ← car, pickup_truck, suv
    van    ← van, work_van
    truck  ← articulated_truck, bus, single_unit_truck, non-motorized_vehicle
    SKIP   ← bicycle, motorcycle, pedestrian, background

Usage
-----
    python data/prepare_miotcd.py --out data/miotcd_prepared
    python data/prepare_miotcd.py --out data/miotcd_prepared --limit 5000
    # --limit N caps each class at N images (useful for quick smoke tests)

After this script completes you will have:
    data/miotcd_prepared/
        train/
            car/   van/   truck/
        val/
            car/   van/   truck/
        test/
            car/   van/   truck/
        stats.json   ← class counts per split

Manual download fallback
------------------------
If automatic download is blocked (firewall / requires cookies), the script
prints the manual URL and expected file name, and can continue from a
partially-downloaded archive.
"""

import argparse
import json
import os
import random
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

# ── Dataset URL ───────────────────────────────────────────────────────────────
MIOTCD_URL  = "https://tcd.miovision.com/static/dataset/MIO-TCD-Classification.tar"
MIOTCD_TAR  = "MIO-TCD-Classification.tar"
MIOTCD_SIZE = "~2.1 GB"

# ── Class remapping ───────────────────────────────────────────────────────────
# MIO-TCD original class name → our label (None = skip)
CLASS_MAP = {
    "bicycle":              None,
    "motorcycle":           None,
    "car":                  "car",
    "pickup_truck":         "car",
    "suv":                  "car",
    "van":                  "van",
    "work_van":             "van",
    "articulated_truck":    "truck",
    "bus":                  "truck",
    "non-motorized_vehicle":"truck",   # includes tuk-tuks, trikes
    "single_unit_truck":    "truck",
    "pedestrian":           None,
    "background":           None,
}

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED   = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
    mb  = downloaded / 1e6
    print(f"\r  {pct:5.1f}%  {mb:.1f} MB", end="", flush=True)


def download(dest_dir: Path):
    tar_path = dest_dir / MIOTCD_TAR
    if tar_path.exists():
        print(f"[Download] Archive already exists: {tar_path}")
        return tar_path

    print(f"[Download] MIO-TCD Classification ({MIOTCD_SIZE})")
    print(f"           URL : {MIOTCD_URL}")
    print(f"           Dest: {tar_path}")
    print("           This may take several minutes on a slow connection.")
    print()
    print("  If automatic download fails, download manually and place the file at:")
    print(f"  {tar_path}")
    print()

    try:
        urllib.request.urlretrieve(MIOTCD_URL, tar_path, reporthook=_progress)
        print()
        print(f"[Download] Complete: {tar_path.stat().st_size / 1e6:.1f} MB")
    except Exception as e:
        print(f"\n[Download] FAILED: {e}")
        print("  Manual steps:")
        print(f"    1. Visit https://tcd.miovision.com/")
        print(f"    2. Download MIO-TCD-Classification.tar  (~2.1 GB)")
        print(f"    3. Place it at: {tar_path}")
        sys.exit(1)

    return tar_path


def extract(tar_path: Path, extract_dir: Path):
    flag = extract_dir / ".extracted"
    if flag.exists():
        print(f"[Extract] Already extracted to {extract_dir}")
        return extract_dir

    print(f"[Extract] Extracting {tar_path.name} → {extract_dir} ...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        members = tf.getmembers()
        for i, m in enumerate(members):
            tf.extract(m, extract_dir)
            if i % 10000 == 0:
                print(f"  {i}/{len(members)} files ...", end="\r")
    print()
    flag.touch()
    print(f"[Extract] Done.")
    return extract_dir


def find_raw_root(extract_dir: Path) -> Path:
    """
    The tar may unpack to MIO-TCD-Classification/ or directly contain class dirs.
    Detect which.
    """
    candidate = extract_dir / "MIO-TCD-Classification"
    if candidate.is_dir():
        return candidate
    # Try to find any known class folder
    for cls in CLASS_MAP:
        if (extract_dir / cls).is_dir():
            return extract_dir
    # Walk one level deeper
    for sub in extract_dir.iterdir():
        if sub.is_dir():
            for cls in CLASS_MAP:
                if (sub / cls).is_dir():
                    return sub
    raise FileNotFoundError(
        f"Cannot find MIO-TCD class directories under {extract_dir}. "
        "Check the archive structure manually.")


def prepare(raw_root: Path, out_dir: Path, limit: int = 0):
    """
    Remap classes and create train/val/test splits.
    """
    random.seed(SEED)
    stats = {split: {"car": 0, "van": 0, "truck": 0} for split in SPLITS}

    for src_cls, dst_cls in CLASS_MAP.items():
        if dst_cls is None:
            print(f"  [skip] {src_cls}")
            continue

        src_folder = raw_root / src_cls
        if not src_folder.is_dir():
            print(f"  [WARN] source folder not found: {src_folder}")
            continue

        images = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))
        random.shuffle(images)
        if limit:
            images = images[:limit]

        n       = len(images)
        n_train = int(n * SPLITS["train"])
        n_val   = int(n * SPLITS["val"])

        split_assign = (
            ["train"] * n_train +
            ["val"]   * n_val +
            ["test"]  * (n - n_train - n_val)
        )

        print(f"  {src_cls:30s} → {dst_cls:5s}   {n:6d} images", end="")

        for img_path, split in zip(images, split_assign):
            dst_folder = out_dir / split / dst_cls
            dst_folder.mkdir(parents=True, exist_ok=True)
            # Prefix with source class to avoid name collisions
            new_name = f"{src_cls}_{img_path.name}"
            shutil.copy2(img_path, dst_folder / new_name)
            stats[split][dst_cls] += 1

        print(f"  (train={n_train} val={n_val} test={n - n_train - n_val})")

    # Save stats
    stats_path = out_dir / "stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n[Stats] Saved to {stats_path}")
    print(json.dumps(stats, indent=2))
    return stats


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",      default="data/miotcd_prepared",
                    help="Output directory for prepared dataset")
    ap.add_argument("--raw",      default="/DATA/prajjwal/GaneshCV/train1",
                    help="Directory containing extracted class folders (default: train1)")
    ap.add_argument("--limit",    type=int, default=0,
                    help="Max images per source class (0=all)")
    ap.add_argument("--skip_download", action="store_true", default=True,
                    help="Skip download/extract (default: True since data is pre-extracted)")
    ap.add_argument("--download", action="store_true",
                    help="Force download even if --raw folder exists")
    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.download:
        tar_path = download(raw_dir)
        extract(tar_path, raw_dir)

    raw_root = find_raw_root(raw_dir)
    print(f"\n[Prepare] Raw root: {raw_root}")
    print(f"[Prepare] Output  : {out_dir}")
    print(f"[Prepare] Limit   : {args.limit if args.limit else 'all'}")
    print()
    prepare(raw_root, out_dir, limit=args.limit)

    print("\n[Done] Dataset ready at:", out_dir)
    print("Next step:")
    print(f"  python train_classifier.py --data {out_dir}")


if __name__ == "__main__":
    main()
