"""
classifier.py  –  Vehicle type classifier (MobileNetV2 or lightweight CNN).

Supports two backbones:
  - MobileNetV2  (recommended, used when trained with --backbone mobilenet)
  - Custom CNN   (lightweight, used when trained with --backbone custom)

The backbone is auto-detected from the saved weights at load time.

Classes (alphabetical ImageFolder order): 0=car, 1=truck, 2=van

Falls back to area + aspect-ratio heuristic when:
  - No model weights are available, OR
  - Crop is too small to be informative.
"""

import os
from collections import deque, Counter
import numpy as np
import cv2

# Try to import torch — graceful degradation if not available
try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

# ── Tuning knobs ──────────────────────────────────────────────────────────────
CONF_THRESHOLD    = 0.55   # reject CNN predictions below this softmax confidence
CLASSIFY_INTERVAL = 3      # re-run CNN once every N frames per track (cache otherwise)
VOTE_WINDOW       = 8      # majority-vote over this many recent predictions per track

# Class indices follow ImageFolder alphabetical folder order: car=0, truck=1, van=2
LABELS = {0: "car", 1: "truck", 2: "van"}
COLORS = {"car": (0, 200, 255), "truck": (100, 255, 100), "van": (255, 165, 0),
          "unknown": (180, 180, 180)}


# ── Model builders ────────────────────────────────────────────────────────────

NUM_CLASSES = 3

def _make_cnn():
    """Build the small 3-class CNN.  Returns nn.Module."""
    class VehicleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.MaxPool2d(2),                                         # 32×32
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),                                         # 16×16
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4),                                 # 4×4
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 3),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    return VehicleCNN()


def _make_mobilenet():
    """Build MobileNetV2 with the same classifier head used during training."""
    from torchvision import models
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, NUM_CLASSES),
    )
    return model


def _detect_backbone(state_dict: dict) -> str:
    """Infer backbone from weight key names."""
    # MobileNetV2 has inverted residual blocks: 'features.1.conv.0.0.weight' etc.
    # Custom CNN has simple sequential keys: 'features.0.weight'
    if any("features.1" in k or "features.2" in k for k in state_dict):
        return "mobilenet"
    return "custom"


# ── Heuristic fallback ────────────────────────────────────────────────────────

def _heuristic_classify(crop, bbox_area: float) -> str:
    """
    Rule-based classifier using bounding-box area and aspect ratio.

    Thresholds are intentionally conservative to reduce false positives.
    A perspective-scale factor can be supplied via bbox_area.
    """
    if crop is None or crop.size == 0:
        return "unknown"

    h, w = crop.shape[:2]
    if h < 4 or w < 4:
        return "unknown"

    aspect = w / max(h, 1)

    # Area thresholds (pixels²) — tuned for typical 720p footage
    # These scale roughly with vehicle size in a mid-distance CCTV shot
    if bbox_area < 1200:
        return "bike"
    if bbox_area > 18000:
        return "truck"

    # Area ambiguous — use aspect ratio
    if aspect > 2.2:
        return "truck"      # long, wide → truck / bus
    if aspect > 1.0:
        return "car"
    return "bike"           # tall and narrow


# ── Public classifier ─────────────────────────────────────────────────────────

class VehicleClassifier:
    """
    Classify vehicle type from a bounding-box crop.

    Parameters
    ----------
    model_path : str or None
        Path to saved .pt weights.  If None or missing, uses heuristic.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(self, model_path=None, device="cpu"):
        self.model = None
        self.device = device
        self._input_size = 64          # updated below if MobileNet detected
        self._label_history: dict[int, deque] = {}  # track_id → recent labels
        self._frame_count:   dict[int, int]   = {}  # track_id → frames seen

        if TORCH_OK and model_path and os.path.exists(model_path):
            try:
                state_dict = torch.load(model_path, map_location=device)
                backbone   = _detect_backbone(state_dict)
                if backbone == "mobilenet":
                    self.model      = _make_mobilenet().to(device)
                    self._input_size = 224
                else:
                    self.model      = _make_cnn().to(device)
                    self._input_size = 64
                self.model.load_state_dict(state_dict)
                self.model.eval()
                print(f"[Classifier] {backbone} loaded from {model_path} "
                      f"(input={self._input_size}px, device={device})")
            except Exception as e:
                print(f"[Classifier] Failed to load model: {e}. Using heuristic.")
                self.model = None
        else:
            if not TORCH_OK:
                print("[Classifier] PyTorch not available — using heuristic classifier.")
            else:
                print("[Classifier] No model weights found — using heuristic classifier.")

    # ── Internal CNN inference ──

    def _cnn_classify(self, crop: np.ndarray) -> tuple:
        """Returns (label, confidence).  confidence=0.0 on failure."""
        try:
            sz  = self._input_size
            img = cv2.resize(crop, (sz, sz))
            img = img[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB, normalise
            mean = np.array([0.485, 0.456, 0.406])
            std  = np.array([0.229, 0.224, 0.225])
            img  = (img - mean) / std
            t = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
            t = t.to(self.device)
            with torch.no_grad():
                logits = self.model(t)
                probs  = torch.softmax(logits, dim=1)
                conf, pred = probs.max(dim=1)
            return LABELS[int(pred.item())], float(conf.item())
        except Exception:
            return "unknown", 0.0

    # ── Public method ──

    def classify(self, crop: np.ndarray, bbox_area: float = 0.0,
                 track_id: int = -1) -> str:
        """
        Return vehicle type label for a crop.

        Parameters
        ----------
        crop       : BGR image crop (may be empty/None)
        bbox_area  : area of the bounding box in pixels (used by heuristic)
        track_id   : per-track frame skipping and majority-vote smoothing when ≥ 0
        """
        # Decide whether to run the CNN this frame for this track
        if track_id >= 0:
            n = self._frame_count.get(track_id, 0)
            self._frame_count[track_id] = n + 1
            should_run = (n % CLASSIFY_INTERVAL == 0)
        else:
            should_run = True

        if should_run:
            if self.model is not None:
                label, conf = self._cnn_classify(crop)
                # Reject low-confidence predictions — don't pollute the vote window
                if conf < CONF_THRESHOLD:
                    label = "unknown"
            else:
                label = _heuristic_classify(crop, bbox_area)

            if track_id >= 0 and label != "unknown":
                if track_id not in self._label_history:
                    self._label_history[track_id] = deque(maxlen=VOTE_WINDOW)
                self._label_history[track_id].append(label)

        # Return majority vote from the rolling window
        hist = self._label_history.get(track_id) if track_id >= 0 else None
        if hist:
            return Counter(hist).most_common(1)[0][0]

        # No history yet (first frame for this track) — run CNN unconditionally
        if self.model is not None:
            label, conf = self._cnn_classify(crop)
            return label if conf >= CONF_THRESHOLD else _heuristic_classify(crop, bbox_area)
        return _heuristic_classify(crop, bbox_area)

    @staticmethod
    def color(vtype: str):
        return COLORS.get(vtype, COLORS["unknown"])


# ── Training script ───────────────────────────────────────────────────────────

def train(data_dir: str, epochs: int = 30, lr: float = 1e-3,
          save_path: str = "models/vehicle_cnn.pt"):
    """
    Train the CNN on a labelled crop dataset.

    data_dir must have subdirectories: bike/, car/, truck/
    Each subdirectory contains .jpg/.png crop images.

    Usage (from repo root):
        python -c "from classifier import train; train('data/crops')"
    """
    if not TORCH_OK:
        print("[Train] PyTorch required for training.")
        return

    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    loader  = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)

    model = _make_cnn()
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    criterion = torch.nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in loader:
            opt.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(imgs)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += len(imgs)
        sched.step()
        print(f"Epoch {epoch:3d}/{epochs}  loss={total_loss/total:.4f}  "
              f"acc={correct/total:.3f}")

    torch.save(model.state_dict(), save_path)
    print(f"[Train] Model saved to {save_path}")
