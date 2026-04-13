#!/usr/bin/env bash
# run_full_pipeline.sh
# ====================
# Complete end-to-end pipeline:
#   1. Prepare MIO-TCD       → classifier crops
#   2. Prepare UA-DETRAC     → counter GT + more crops
#   3. Train classifier      → models/vehicle_cnn_best.pt
#   4. Evaluate counter      → results/summary.txt
#
# Edit the variables below to match your environment.
# Run: bash run_full_pipeline.sh
#
# Estimated total time (reasonable CPU/GPU machine):
#   MIO-TCD download    :  ~30 min (2.1 GB)
#   UA-DETRAC download  :  ~20 min (1.5 GB)
#   Data preparation    :  ~60 min
#   Training (CPU)      :  ~4–8 h for 40 epochs on full data
#   Training (GPU)      :  ~30–60 min
#   Evaluation          :  ~20 min (60 sequences)

set -e  # exit on error

# ── Configuration ─────────────────────────────────────────────────────────────
RAW_MIOTCD="data/miotcd_raw"
RAW_DETRAC="data/detrac_raw"
PREP_MIOTCD="data/miotcd_prepared"
PREP_DETRAC="data/detrac_prepared"
MODEL_DIR="models"
LOG_DIR="logs"
RESULTS_DIR="results"
BACKBONE="mobilenet"   # or "custom" for the lightweight CNN
EPOCHS=40
BATCH=64
MAX_SEQS=0            # 0 = all sequences; set to 5 for a quick test
CROPS_PER_SEQ=500     # max crops per class per sequence

echo "============================================================"
echo "  Vehicle Counter — Full Training Pipeline"
echo "============================================================"

# ── Step 1: Prepare MIO-TCD ────────────────────────────────────────────────
echo ""
echo "[1/4] Preparing MIO-TCD Classification dataset ..."
python data/prepare_miotcd.py \
    --raw "$RAW_MIOTCD" \
    --out "$PREP_MIOTCD"

# ── Step 2: Prepare UA-DETRAC ──────────────────────────────────────────────
echo ""
echo "[2/4] Preparing UA-DETRAC dataset ..."
python data/prepare_detrac.py \
    --raw        "$RAW_DETRAC" \
    --out        "$PREP_DETRAC" \
    --max_seqs   $MAX_SEQS \
    --crops_per_seq $CROPS_PER_SEQ

# ── Step 3: Train classifier ───────────────────────────────────────────────
echo ""
echo "[3/4] Training classifier ..."
python train_classifier.py \
    --data     "$PREP_MIOTCD" "$PREP_DETRAC/crops" \
    --backbone $BACKBONE \
    --pretrained \
    --epochs   $EPOCHS \
    --batch    $BATCH \
    --out_dir  $MODEL_DIR \
    --log_dir  $LOG_DIR

# ── Step 4: Evaluate counter on DETRAC sequences ──────────────────────────
echo ""
echo "[4/4] Evaluating counter on UA-DETRAC ..."
python eval_counter.py \
    --seqs  "$RAW_DETRAC/DETRAC-train-data" \
    --gt    "$PREP_DETRAC/gt_csv" \
    --model "$MODEL_DIR/vehicle_cnn_best.pt" \
    --out   $RESULTS_DIR

echo ""
echo "============================================================"
echo "  DONE"
echo "  Model   : $MODEL_DIR/vehicle_cnn_best.pt"
echo "  Results : $RESULTS_DIR/summary.txt"
echo "  Log     : $LOG_DIR/train_log.csv"
echo "============================================================"
