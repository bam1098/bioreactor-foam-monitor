"""TorchScript model loader with integrity verification and graceful fallback."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from ..domain.entities import SegmentationSignal
from ..domain.interfaces import ISegmentationModel
from ..ml.dataset import IMG_SIZE

logger = logging.getLogger(__name__)

BACKGROUND, LIQUID, FOAM = 0, 1, 2


class TorchScriptSegmentationModel:
    """Implements ISegmentationModel using a TorchScript .pt file."""

    def __init__(self, model_path: Path, hash_path: Optional[Path] = None) -> None:
        self._model_path = model_path
        self._hash_path = hash_path
        self._model: Optional[torch.jit.ScriptModule] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load()

    def _verify_hash(self) -> bool:
        if self._hash_path is None or not self._hash_path.exists():
            logger.warning("No hash file found; skipping integrity check")
            return True
        expected = self._hash_path.read_text().strip()
        actual = hashlib.sha256(self._model_path.read_bytes()).hexdigest()
        if actual != expected:
            logger.error("Model hash mismatch! expected=%s actual=%s", expected, actual)
            return False
        return True

    def _load(self) -> None:
        if not self._model_path.exists():
            raise FileNotFoundError(f"Model not found: {self._model_path}")
        if not self._verify_hash():
            raise RuntimeError("Model integrity check failed")
        try:
            self._model = torch.jit.load(str(self._model_path), map_location=self._device)
            self._model.eval()
            logger.info("Loaded model from %s on %s", self._model_path, self._device)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise

    def predict(self, frame: np.ndarray) -> SegmentationSignal:
        """Run inference on a BGR uint8 frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = self._model(tensor)            # (1, C, H, W)
            probs = torch.softmax(logits, dim=1)    # (1, C, H, W)

        probs_np = probs[0].cpu().numpy()           # (C, H, W)
        pred_class = probs_np.argmax(axis=0)        # (H, W)
        total_pixels = pred_class.size

        foam_fraction = float((pred_class == FOAM).sum()) / total_pixels
        liquid_fraction = float((pred_class == LIQUID).sum()) / total_pixels
        confidence = float(probs_np.max(axis=0).mean())

        return SegmentationSignal(
            foam_fraction=foam_fraction,
            liquid_fraction=liquid_fraction,
            confidence=confidence,
        )
