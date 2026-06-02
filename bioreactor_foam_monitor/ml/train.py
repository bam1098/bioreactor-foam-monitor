"""Train the U-Net and export to TorchScript.

Usage:
    python -m bioreactor_foam_monitor.ml.train
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from .dataset import SyntheticBioreactorDataset, IMG_SIZE
from .unet import UNet

MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = MODEL_DIR / "segmentation.torchscript"
HASH_PATH = MODEL_DIR / "segmentation.sha256"


def _iou_per_class(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 3) -> list[float]:
    ious = []
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    for cls in range(num_classes):
        p = pred_flat == cls
        t = target_flat == cls
        intersection = (p & t).sum().item()
        union = (p | t).sum().item()
        ious.append(intersection / union if union > 0 else float("nan"))
    return ious


def train(
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    device_str: str = "auto",
) -> Path:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
        if device_str == "auto" else device_str
    )
    print(f"Training on {device}")

    dataset = SyntheticBioreactorDataset(size=2000)
    val_size = 200
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=3, num_classes=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr * 10, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state: dict | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item()
                all_preds.append(logits.argmax(1).cpu())
                all_labels.append(labels.cpu())

        preds_cat = torch.cat(all_preds)
        labels_cat = torch.cat(all_labels)
        ious = _iou_per_class(preds_cat, labels_cat)
        mean_iou = sum(v for v in ious if v == v) / 3  # skip NaN

        tl = train_loss / len(train_loader)
        vl = val_loss / len(val_loader)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs} | train={tl:.4f} val={vl:.4f} "
            f"mIoU={mean_iou:.3f} IoU=[bg:{ious[0]:.3f} liq:{ious[1]:.3f} foam:{ious[2]:.3f}] "
            f"({elapsed:.1f}s)"
        )

        if vl < best_val_loss:
            best_val_loss = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return _export(model, device)


def _export(model: UNet, device: torch.device) -> Path:
    MODEL_DIR.mkdir(exist_ok=True)
    model.eval()
    example = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    scripted = torch.jit.trace(model, example)
    scripted.save(str(MODEL_PATH))

    # Write SHA-256 for integrity verification
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    HASH_PATH.write_text(digest)

    print(f"Model saved to {MODEL_PATH}")
    print(f"SHA-256: {digest}")
    return MODEL_PATH


if __name__ == "__main__":
    train()
