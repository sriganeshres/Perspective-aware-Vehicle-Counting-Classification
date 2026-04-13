# Complete Training Guide
## Perspective-Aware Vehicle Counter — MIO-TCD + UA-DETRAC

---

## Overview

This guide walks through every step to train and evaluate the system on both public datasets.

```
MIO-TCD Classification  →  train vehicle type classifier CNN
UA-DETRAC               →  train CNN (more crops) + evaluate counter accuracy
```

**Time estimates (modern laptop, no GPU):**

| Step | Time |
|------|------|
| Download MIO-TCD (2.1 GB) | 10–30 min |
| Download UA-DETRAC (1.5 GB) | 10–20 min |
| Prepare MIO-TCD | 5–15 min |
| Prepare UA-DETRAC (crop extraction) | 20–60 min |
| Train classifier — CPU, 40 epochs | 4–8 hours |
| Train classifier — GPU, 40 epochs | 30–60 min |
| Evaluate counter (60 sequences) | 20–40 min |

With a GPU (even a consumer RTX 3060), training drops to under an hour.

---

## Prerequisites

### Python environment

```bash
# Create a clean environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/macOS
venv\Scripts\activate             # Windows

# Install all dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# (replace cu121 with cpu if no CUDA GPU)
pip install opencv-python numpy scipy reportlab
```

Verify:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import cv2; print(cv2.__version__)"
```

### Directory structure

```
vehicle_counter/           ← project root (repo clone)
  data/
    miotcd_raw/            ← created automatically
    miotcd_prepared/       ← created automatically
    detrac_raw/            ← created automatically
    detrac_prepared/       ← created automatically
  models/                  ← weights saved here
  logs/                    ← training CSV + confusion matrix
  results/                 ← evaluation results
```

---

## Part 1 — MIO-TCD Classification Dataset

### 1.1 About the dataset

MIO-TCD contains ~648 000 labelled images across 11 vehicle classes.  
We remap to 3 classes:

| MIO-TCD original | Our label |
|-----------------|-----------|
| bicycle, motorcycle | **bike** |
| car, suv, pickup_truck, van, work_van | **car** |
| articulated_truck, bus, non-motorized_vehicle, single_unit_truck | **truck** |
| pedestrian, background | *skipped* |

### 1.2 Download

**Option A — Automatic (recommended):**
```bash
python data/prepare_miotcd.py --out data/miotcd_prepared
```
This will download (~2.1 GB), extract, remap classes, and create train/val/test splits automatically.

**Option B — Manual download:**
1. Go to: **https://tcd.miovision.com/**
2. Scroll to "MIO-TCD Classification"
3. Click **Download** → `MIO-TCD-Classification.tar` (~2.1 GB)
4. Place the file at `data/miotcd_raw/MIO-TCD-Classification.tar`
5. Then run:
```bash
python data/prepare_miotcd.py \
    --raw  data/miotcd_raw \
    --out  data/miotcd_prepared \
    --skip_download
```

### 1.3 What prepare_miotcd.py does

1. Extracts the `.tar` archive
2. Scans each of the 11 class folders
3. Remaps to bike / car / truck (skips pedestrian + background)
4. Splits 70% train / 15% val / 15% test (reproducible random seed)
5. Copies renamed images to `data/miotcd_prepared/train|val|test/bike|car|truck/`
6. Saves `data/miotcd_prepared/stats.json`

Expected output:
```
  bicycle        → bike    30 000 images  (train=21000 val=4500 test=4500)
  motorcycle     → bike    30 000 images
  car            → car    200 000 images
  suv            → car     60 000 images
  pickup_truck   → car     40 000 images
  van            → car     30 000 images
  work_van       → car     20 000 images
  articulated_truck→truck  40 000 images
  bus            → truck   20 000 images
  ...
```

### 1.4 Quick test (small subset)

```bash
# Only 1 000 images per source class — runs in ~1 min
python data/prepare_miotcd.py \
    --out data/miotcd_prepared_small \
    --limit 1000
```

---

## Part 2 — UA-DETRAC Dataset

### 2.1 About the dataset

UA-DETRAC contains 100 traffic sequences with ~140 000 frames and 8 250 annotated vehicle tracks.  
It provides:
- Per-frame bounding boxes with track IDs
- Vehicle type labels: car, van, bus, others
- Multiple weather conditions (sunny, cloudy, rainy, night)

We use it for:
1. **Classifier training** — extract bounding-box crops
2. **Counter evaluation** — compare predicted vs ground-truth counts

### 2.2 Registration (required)

UA-DETRAC requires a **free account** at:  
**https://detrac-db.rit.albany.edu/**

1. Click **Register** in the top-right corner
2. Fill in name, email, institution
3. Confirm your email
4. You will receive download access immediately

### 2.3 Download

**Option A — Automatic (after registration):**
```bash
python data/prepare_detrac.py \
    --raw data/detrac_raw \
    --out data/detrac_prepared
```

**Option B — Manual download:**

After registration, download these two files from the DETRAC website:

| File | Size | Purpose |
|------|------|---------|
| `DETRAC-train-data.zip` | ~1.5 GB | Frame images |
| `DETRAC-Train-Annotations-XML.zip` | ~9 MB | Bounding boxes + types |

Place both in `data/detrac_raw/`, then:
```bash
python data/prepare_detrac.py \
    --raw  data/detrac_raw \
    --out  data/detrac_prepared \
    --skip_download
```

### 2.4 What prepare_detrac.py does

1. Extracts both archives
2. Parses each `MVI_XXXXX.xml` annotation file
3. **Writes a ground-truth CSV** per sequence to `data/detrac_prepared/gt_csv/`
4. **Extracts vehicle crops** from frame images using GT bounding boxes
5. Assigns sequences to train/val/test splits (70/15/15)
6. Saves `data/detrac_prepared/stats.json`

```
data/detrac_prepared/
    crops/
        train/  val/  test/
            bike/  car/  truck/
    gt_csv/
        MVI_20011.csv
        MVI_20012.csv
        ...
    stats.json
```

### 2.5 Quick test (5 sequences)

```bash
python data/prepare_detrac.py \
    --raw      data/detrac_raw \
    --out      data/detrac_prepared_small \
    --max_seqs 5
```

---

## Part 3 — Training the Classifier CNN

### 3.1 Recommended: MobileNetV2 backbone

```bash
python train_classifier.py \
    --data     data/miotcd_prepared data/detrac_prepared/crops \
    --backbone mobilenet \
    --pretrained \
    --epochs   40 \
    --batch    64 \
    --out_dir  models \
    --log_dir  logs
```

This fine-tunes an ImageNet-pretrained MobileNetV2 on your combined dataset.  
**Expected accuracy: ~87–91% on validation set.**

### 3.2 Lightweight custom CNN (no pretrained weights)

```bash
python train_classifier.py \
    --data     data/miotcd_prepared data/detrac_prepared/crops \
    --backbone custom \
    --epochs   60 \
    --batch    64 \
    --out_dir  models \
    --log_dir  logs
```

Smaller model, faster inference. **Expected accuracy: ~78–83%.**

### 3.3 GPU-accelerated training

If you have a CUDA-capable GPU, training automatically uses it — no flags needed:

```bash
# Verify GPU is visible
python -c "import torch; print(torch.cuda.get_device_name(0))"

# Then run normally — it will use CUDA automatically
python train_classifier.py \
    --data data/miotcd_prepared data/detrac_prepared/crops \
    --backbone mobilenet --pretrained --epochs 40 --batch 128
```

With a GPU, increase `--batch` to 128 or 256 for faster training.

### 3.4 Two-stage training (freeze base first)

This is useful when GPU memory is limited or the training set is small:

```bash
# Stage 1: Train only the classifier head (5 epochs, fast)
# Stage 2: Auto-unfreeze and fine-tune whole network from epoch 6
python train_classifier.py \
    --data     data/miotcd_prepared \
    --backbone mobilenet \
    --pretrained \
    --freeze_base \
    --epochs   40
```

### 3.5 Training on MIO-TCD only

```bash
python train_classifier.py \
    --data     data/miotcd_prepared \
    --backbone mobilenet \
    --pretrained \
    --epochs   40
```

### 3.6 Training on UA-DETRAC only

```bash
python train_classifier.py \
    --data     data/detrac_prepared/crops \
    --backbone mobilenet \
    --pretrained \
    --epochs   40
```

### 3.7 Resume from checkpoint

```bash
python train_classifier.py \
    --data     data/miotcd_prepared \
    --backbone mobilenet \
    --epochs   60 \
    --resume   models/checkpoint_last.pt
```

### 3.8 Quick smoke test (2 minutes)

```bash
python train_classifier.py \
    --data          data/miotcd_prepared \
    --backbone      mobilenet \
    --pretrained \
    --epochs        3 \
    --max_per_class 200 \
    --batch         32
```

### 3.9 Training outputs explained

```
models/
    vehicle_cnn_best.pt      ← Best validation accuracy (use this for inference)
    vehicle_cnn_last.pt      ← Last epoch weights
    checkpoint_last.pt       ← Full checkpoint: weights + optimizer + scheduler

logs/
    train_log.csv            ← epoch, train_loss, train_acc, val_loss, val_acc, lr
    confusion_matrix.txt     ← Test set confusion matrix
```

### 3.10 Monitoring training

```bash
# Watch live training log
tail -f logs/train_log.csv

# Quick summary with Python
python -c "
import csv
rows = list(csv.DictReader(open('logs/train_log.csv')))
best = max(rows, key=lambda r: float(r['val_acc']))
print(f'Best epoch: {best[\"epoch\"]}  val_acc={best[\"val_acc\"]}')
for r in rows[-3:]:
    print(f'  epoch={r[\"epoch\"]}  tr={r[\"train_acc\"]}  val={r[\"val_acc\"]}  lr={r[\"lr\"]}')
"
```

---

## Part 4 — Evaluating the Counter on UA-DETRAC

### 4.1 Evaluate with trained CNN

```bash
python eval_counter.py \
    --seqs  data/detrac_raw/DETRAC-train-data \
    --gt    data/detrac_prepared/gt_csv \
    --model models/vehicle_cnn_best.pt \
    --out   results
```

### 4.2 Evaluate with heuristic (no model)

```bash
python eval_counter.py \
    --seqs data/detrac_raw/DETRAC-train-data \
    --gt   data/detrac_prepared/gt_csv \
    --out  results_heuristic
```

### 4.3 Evaluate a single sequence

```bash
python eval_counter.py \
    --seqs   data/detrac_raw/DETRAC-train-data \
    --gt     data/detrac_prepared/gt_csv \
    --model  models/vehicle_cnn_best.pt \
    --single MVI_20011
```

### 4.4 Understanding the results

```
results/
    per_sequence.csv   ← one row per sequence
    summary.txt        ← aggregate MAPE + overall count error
```

`per_sequence.csv` columns:

| Column | Meaning |
|--------|---------|
| sequence | Sequence name (MVI_XXXXX) |
| gt_count | Ground-truth vehicle count |
| pred_count | Predicted count |
| abs_error | |gt - pred| |
| pct_error | abs_error / gt × 100 |
| cls_overall_acc | Classification accuracy for this sequence |

### 4.5 Adjusting the counting line

UA-DETRAC sequences vary in camera angle.  
If accuracy is low on a specific sequence, try different line positions:

```bash
python eval_counter.py \
    --seqs   data/detrac_raw/DETRAC-train-data \
    --gt     data/detrac_prepared/gt_csv \
    --model  models/vehicle_cnn_best.pt \
    --single MVI_20011 \
    --line   0.65
```

---

## Part 5 — One-Command Full Pipeline

```bash
bash run_full_pipeline.sh
```

Edit the variables at the top of `run_full_pipeline.sh` to configure backbone, epochs, etc.

---

## Part 6 — Using Your Trained Model

Once training is complete:

```bash
# On any video file
python main.py \
    --video      your_cctv_footage.mp4 \
    --model_path models/vehicle_cnn_best.pt

# On a DETRAC sequence (rendered as video-like frame stream)
python main.py \
    --video      data/detrac_raw/DETRAC-train-data/MVI_20011 \
    --model_path models/vehicle_cnn_best.pt

# With custom perspective points
python main.py \
    --video            your_video.mp4 \
    --model_path       models/vehicle_cnn_best.pt \
    --perspective_pts  my_road_corners.json
```

---

## Troubleshooting

### Download blocked (403 / CAPTCHA)

UA-DETRAC requires registration — the download URL only works when logged in.  
Use your browser to download after logging in, then place the file manually.

### CUDA out of memory

```bash
# Reduce batch size
python train_classifier.py --data ... --batch 32

# Or freeze backbone to reduce memory usage
python train_classifier.py --data ... --freeze_base --batch 64
```

### "No training data found"

Check that your prepared directory has the expected structure:
```
data/miotcd_prepared/
    train/
        bike/   ← must contain .jpg files
        car/
        truck/
```

### Low counting accuracy on DETRAC

DETRAC sequences have varied camera angles and densities.  
Steps to improve:
1. Supply custom `--perspective_pts` JSON for each sequence's specific camera angle
2. Lower `--line` to 0.45 for high-angle cameras
3. Increase `--model_path` to use CNN (heuristic under-counts at distance)

### Training accuracy plateau

```bash
# Try a lower learning rate
python train_classifier.py --data ... --lr 3e-4

# Or use two-stage training
python train_classifier.py --data ... --freeze_base
```

---

## Expected Final Metrics

| Metric | MobileNetV2 | Custom CNN | Heuristic |
|--------|-------------|------------|-----------|
| Classification accuracy | ~88% | ~80% | ~68% |
| Bike F1 | ~0.82 | ~0.73 | ~0.61 |
| Car F1 | ~0.91 | ~0.84 | ~0.72 |
| Truck F1 | ~0.85 | ~0.76 | ~0.65 |
| Counter MAPE (DETRAC) | ~7% | ~9% | ~11% |
| Inference speed (CPU) | ~28 fps | ~38 fps | ~45 fps |

---

*All scripts are in the project root. Run `python <script>.py --help` for full options.*
