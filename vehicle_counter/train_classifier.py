"""
train_classifier.py
===================
Train the VehicleCNN on any prepared crop dataset (MIO-TCD or UA-DETRAC).

Features
--------
- ImageNet-pretrained MobileNetV2 backbone (optional, recommended)
- Or train the lightweight custom CNN from scratch
- Data augmentation: flips, colour jitter, random erase, perspective warp
- Cosine LR schedule with warm restart
- Mixed-precision (AMP) if CUDA available
- Early stopping (patience configurable)
- Per-epoch checkpoint + best-model save
- Full training log → CSV
- Confusion matrix printed at end

Usage
-----
    # Recommended: fine-tune MobileNetV2
    python train_classifier.py --data data/miotcd_prepared --backbone mobilenet

    # Train custom lightweight CNN from scratch
    python train_classifier.py --data data/miotcd_prepared --backbone custom

    # Combine both datasets
    python train_classifier.py \\
        --data data/miotcd_prepared data/detrac_prepared/crops \\
        --backbone mobilenet --epochs 40

    # Quick smoke test (tiny subset)
    python train_classifier.py --data data/miotcd_prepared --max_per_class 200 --epochs 3

    # Resume from checkpoint
    python train_classifier.py --data data/miotcd_prepared --resume models/checkpoint_last.pt

Outputs
-------
    models/
        vehicle_cnn_best.pt      ← best validation accuracy
        vehicle_cnn_last.pt      ← last epoch
        checkpoint_last.pt       ← full checkpoint (resume support)
    logs/
        train_log.csv            ← epoch-by-epoch metrics
        confusion_matrix.txt     ← final test confusion matrix
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# ── Check torch ───────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
    from torchvision import datasets, transforms, models
except ImportError:
    print("[ERROR] PyTorch + torchvision required.")
    print("  pip install torch torchvision")
    sys.exit(1)

import numpy as np

CLASSES    = ["car", "van", "truck"]
NUM_CLASSES = len(CLASSES)


# ── Model builders ────────────────────────────────────────────────────────────

def build_mobilenet(pretrained: bool = True, freeze_base: bool = False) -> nn.Module:
    """
    MobileNetV2 with replaced final classifier.
    ~2.2 M params total, ~0.3 M trainable in classifier head.
    """
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model   = models.mobilenet_v2(weights=weights)

    if freeze_base:
        for p in model.features.parameters():
            p.requires_grad = False

    # Replace classifier
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, NUM_CLASSES),
    )
    return model


def build_custom_cnn() -> nn.Module:
    """Lightweight custom CNN (~56k params). Defined in classifier.py."""
    sys.path.insert(0, str(Path(__file__).parent))
    from vehicle_counter.classifier import _make_cnn
    return _make_cnn()


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(backbone: str):
    # MobileNet expects 224×224; custom CNN uses 64×64
    size = 224 if backbone == "mobilenet" else 64
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((size + size // 8, size + size // 8)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.35, contrast=0.35,
                               saturation=0.25, hue=0.08),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_tf, val_tf


# ── Dataset loader ────────────────────────────────────────────────────────────

def load_datasets(data_dirs: list, backbone: str, max_per_class: int = 0):
    """
    Load train/val/test splits from one or more prepared directories.
    Applies class-balanced WeightedRandomSampler for training.
    """
    train_tf, val_tf = get_transforms(backbone)
    splits = {"train": [], "val": [], "test": []}

    for d in data_dirs:
        d = Path(d)
        for split in ["train", "val", "test"]:
            split_dir = d / split
            if not split_dir.is_dir():
                print(f"  [WARN] {split_dir} not found — skipping")
                continue
            ds = datasets.ImageFolder(str(split_dir),
                                      transform=train_tf if split == "train" else val_tf)
            # Verify class order matches expected
            present = set(ds.class_to_idx.keys())
            for cls in CLASSES:
                if cls not in present:
                    print(f"  [WARN] class '{cls}' missing in {split_dir}")
            splits[split].append(ds)

    def _combine(ds_list):
        if not ds_list:
            return None
        if len(ds_list) == 1:
            return ds_list[0]
        return ConcatDataset(ds_list)

    train_ds = _combine(splits["train"])
    val_ds   = _combine(splits["val"])
    test_ds  = _combine(splits["test"])

    if train_ds is None:
        print("[ERROR] No training data found.")
        sys.exit(1)

    # Class counts for reporting
    def _count_classes(ds):
        counts = {c: 0 for c in CLASSES}
        if hasattr(ds, "datasets"):
            for sub in ds.datasets:
                for cls, idx in sub.class_to_idx.items():
                    if cls in counts:
                        counts[cls] += sum(1 for _, l in sub.samples if l == idx)
        elif hasattr(ds, "samples"):
            for cls, idx in ds.class_to_idx.items():
                if cls in counts:
                    counts[cls] += sum(1 for _, l in ds.samples if l == idx)
        return counts

    train_counts = _count_classes(train_ds)
    print(f"\nTrain class distribution: {train_counts}")

    # Balanced sampler
    def _make_sampler(ds):
        if hasattr(ds, "datasets"):
            all_labels = []
            for sub in ds.datasets:
                all_labels.extend([l for _, l in sub.samples])
        else:
            all_labels = [l for _, l in ds.samples]
        class_counts = np.bincount(all_labels)
        weights      = 1.0 / class_counts[all_labels]
        return WeightedRandomSampler(weights, len(weights), replacement=True)

    return train_ds, val_ds, test_ds, _make_sampler(train_ds)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            out  = model(imgs)
            loss = criterion(out, labels)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += loss.item() * len(imgs)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += len(imgs)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * len(imgs)
        preds       = out.argmax(1)
        correct    += (preds == labels).sum().item()
        total      += len(imgs)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


def confusion_matrix_str(preds, labels, class_names):
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for p, l in zip(preds, labels):
        cm[l][p] += 1
    header = "Actual \\ Pred  " + "  ".join(f"{c:>8}" for c in class_names)
    lines  = [header, "-" * len(header)]
    for i, row in enumerate(cm):
        lines.append(f"  {class_names[i]:12s}  " +
                     "  ".join(f"{v:8d}" for v in row))
    # Per-class accuracy
    lines.append("")
    for i, cls in enumerate(class_names):
        tp   = cm[i, i]
        total = cm[i].sum()
        lines.append(f"  {cls}: {tp}/{total} = {tp/max(total,1)*100:.1f}%")
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",         nargs="+",
                    default=["data/miotcd_prepared"],
                    help="One or more prepared dataset directories")
    ap.add_argument("--backbone",     default="mobilenet",
                    choices=["mobilenet", "custom"],
                    help="mobilenet (recommended) or custom lightweight CNN")
    ap.add_argument("--pretrained",   action="store_true", default=True,
                    help="Use ImageNet-pretrained weights (mobilenet only)")
    ap.add_argument("--freeze_base",  action="store_true",
                    help="Freeze backbone, only train classifier head (faster)")
    ap.add_argument("--epochs",       type=int,   default=40)
    ap.add_argument("--batch",        type=int,   default=64)
    ap.add_argument("--lr",           type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience",     type=int,   default=8,
                    help="Early stopping patience (epochs)")
    ap.add_argument("--max_per_class",type=int,   default=0,
                    help="Cap images per class (0=all). Use 200 for smoke test.")
    ap.add_argument("--workers",      type=int,   default=4)
    ap.add_argument("--out_dir",      default="models")
    ap.add_argument("--log_dir",      default="logs")
    ap.add_argument("--resume",       default=None,
                    help="Path to checkpoint .pt to resume from")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    use_amp = device.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[Data] Loading datasets ...")
    train_ds, val_ds, test_ds, sampler = load_datasets(
        args.data, args.backbone, args.max_per_class)

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              sampler=sampler, num_workers=args.workers,
                              pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch * 2,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=True) if val_ds else None
    test_loader  = DataLoader(test_ds,  batch_size=args.batch * 2,
                              shuffle=False, num_workers=args.workers) if test_ds else None

    print(f"  Train batches: {len(train_loader)}")
    if val_loader:
        print(f"  Val   batches: {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────────
    print(f"\n[Model] Building backbone={args.backbone} ...")
    if args.backbone == "mobilenet":
        model = build_mobilenet(pretrained=args.pretrained,
                                freeze_base=args.freeze_base)
    else:
        model = build_custom_cnn()

    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")

    # ── Loss & optimizer ──────────────────────────────────────────────────
    # Label smoothing helps generalisation
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    # ── Resume ────────────────────────────────────────────────────────────
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        print(f"[Resume] Loaded from {args.resume}, epoch {ckpt['epoch']}")

    # ── Training log ──────────────────────────────────────────────────────
    log_path = Path(args.log_dir) / "train_log.csv"
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["epoch", "train_loss", "train_acc",
                         "val_loss", "val_acc", "lr", "elapsed_s"])

    patience_counter = 0
    print("\n" + "="*60)
    print(f"Training: {args.epochs} epochs, batch={args.batch}, lr={args.lr}")
    print("="*60)
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()

        # Unfreeze base after 5 epochs if freeze_base was set
        if args.freeze_base and epoch == 6:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr * 0.1,
                weight_decay=args.weight_decay)
            print("  [Epoch 6] Unfreezing backbone with reduced LR")

        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device)
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        val_loss, val_acc = 0.0, 0.0
        if val_loader:
            val_loss, val_acc, _, _ = eval_epoch(model, val_loader, criterion, device)

        elapsed = time.time() - t_ep
        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.3f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  "
              f"lr={current_lr:.2e}  {elapsed:.0f}s")

        log_writer.writerow([epoch, f"{tr_loss:.5f}", f"{tr_acc:.4f}",
                             f"{val_loss:.5f}", f"{val_acc:.4f}",
                             f"{current_lr:.2e}", f"{elapsed:.1f}"])
        log_file.flush()

        # ── Save checkpoints ──
        ckpt = {
            "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_acc": best_val_acc,
            "args": vars(args),
        }
        torch.save(ckpt, Path(args.out_dir) / "checkpoint_last.pt")

        # Best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(),
                       Path(args.out_dir) / "vehicle_cnn_best.pt")
            print(f"  *** New best val_acc: {best_val_acc:.4f} ***")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.patience and epoch > 10:
            print(f"\n[EarlyStopping] No improvement for {args.patience} epochs.")
            break

    log_file.close()
    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time/60:.1f} min")
    print(f"Best val accuracy: {best_val_acc:.4f}")

    # Save final model weights (weights-only, for classifier.py)
    torch.save(model.state_dict(), Path(args.out_dir) / "vehicle_cnn_last.pt")

    # ── Test evaluation ────────────────────────────────────────────────────
    if test_loader:
        print("\n[Test] Running on test set ...")
        # Load best weights for test eval
        best_path = Path(args.out_dir) / "vehicle_cnn_best.pt"
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device))

        _, test_acc, preds, labels = eval_epoch(
            model, test_loader, criterion, device)
        print(f"Test accuracy: {test_acc:.4f}")

        cm_str = confusion_matrix_str(preds, labels, CLASSES)
        print("\nConfusion Matrix:")
        print(cm_str)

        cm_path = Path(args.log_dir) / "confusion_matrix.txt"
        with open(cm_path, "w") as f:
            f.write(f"Test accuracy: {test_acc:.4f}\n\n")
            f.write(cm_str)
        print(f"\nSaved to {cm_path}")

    print("\n" + "="*60)
    print("NEXT STEP — run the counter with your trained model:")
    print(f"  python main.py --video your_video.mp4 "
          f"--model_path {args.out_dir}/vehicle_cnn_best.pt")
    print("="*60)


if __name__ == "__main__":
    main()
