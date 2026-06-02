"""Synthetic bioreactor frame generator.

Each frame shows a rectangular vessel cross-section with three layers:
  - Background (outside vessel walls)
  - Liquid (lower portion, dark blue-ish)
  - Foam (upper portion above liquid, white/textured)

Labels use class IDs: 0=background, 1=liquid, 2=foam.
"""
from __future__ import annotations

import random
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMG_SIZE = 256
NUM_CLASSES = 3
BACKGROUND, LIQUID, FOAM = 0, 1, 2


def _render_frame(
    liquid_top: float,   # normalised 0-1, measured from bottom
    foam_top: float,     # normalised 0-1, above liquid_top
    noise_level: float = 0.05,
    lighting_shift: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (bgr_image uint8 HxWx3, label uint8 HxW)."""
    h = w = IMG_SIZE
    img = np.zeros((h, w, 3), dtype=np.float32)
    label = np.zeros((h, w), dtype=np.uint8)

    # Vessel walls (10% margins on each side)
    margin = int(w * 0.10)
    vessel_left = margin
    vessel_right = w - margin
    vessel_top_px = int(h * 0.05)
    vessel_bot_px = int(h * 0.95)
    vessel_h = vessel_bot_px - vessel_top_px

    liquid_top_px = vessel_bot_px - int(liquid_top * vessel_h)
    foam_top_px = liquid_top_px - int((foam_top - liquid_top) * vessel_h)
    foam_top_px = max(vessel_top_px, foam_top_px)

    # Background: medium grey
    img[:] = [0.35, 0.35, 0.35]

    # Vessel interior background
    img[vessel_top_px:vessel_bot_px, vessel_left:vessel_right] = [0.25, 0.25, 0.25]
    label[vessel_top_px:vessel_bot_px, vessel_left:vessel_right] = BACKGROUND

    # Liquid layer (BGR: dark amber)
    img[liquid_top_px:vessel_bot_px, vessel_left:vessel_right] = [0.10, 0.25, 0.45]
    label[liquid_top_px:vessel_bot_px, vessel_left:vessel_right] = LIQUID

    # Foam layer: white with bubble texture
    foam_region = img[foam_top_px:liquid_top_px, vessel_left:vessel_right]
    foam_h = liquid_top_px - foam_top_px
    foam_w = vessel_right - vessel_left
    if foam_h > 0 and foam_w > 0:
        bubble_noise = np.random.rand(foam_h, foam_w, 3).astype(np.float32) * 0.3
        img[foam_top_px:liquid_top_px, vessel_left:vessel_right] = np.clip(0.75 + bubble_noise, 0, 1)
        label[foam_top_px:liquid_top_px, vessel_left:vessel_right] = FOAM

    # Vessel wall lines
    cv2.line(img, (vessel_left, vessel_top_px), (vessel_left, vessel_bot_px), (0.6, 0.6, 0.6), 3)
    cv2.line(img, (vessel_right, vessel_top_px), (vessel_right, vessel_bot_px), (0.6, 0.6, 0.6), 3)
    cv2.line(img, (vessel_left, vessel_bot_px), (vessel_right, vessel_bot_px), (0.6, 0.6, 0.6), 3)

    # Global noise + lighting
    img += np.random.randn(h, w, 3).astype(np.float32) * noise_level
    img += lighting_shift
    img = np.clip(img, 0, 1)

    bgr = (img * 255).astype(np.uint8)
    return bgr, label


class SyntheticBioreactorDataset(Dataset):
    def __init__(self, size: int = 2000, img_size: int = IMG_SIZE) -> None:
        self.size = size
        self.img_size = img_size
        # Pre-generate random params for reproducibility
        rng = np.random.default_rng(42)
        self.liquid_tops = rng.uniform(0.30, 0.70, size)
        self.foam_heights = rng.uniform(0.05, 0.25, size)
        self.noise_levels = rng.uniform(0.02, 0.08, size)
        self.lighting_shifts = rng.uniform(-0.05, 0.05, size)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        lt = float(self.liquid_tops[idx])
        ft = lt + float(self.foam_heights[idx])
        bgr, label = _render_frame(lt, min(ft, 0.95), self.noise_levels[idx], self.lighting_shifts[idx])

        # HWC BGR uint8 -> CHW RGB float32 normalised
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        lbl_tensor = torch.from_numpy(label).long()
        return img_tensor, lbl_tensor


def generate_frame(liquid_top: float, foam_top: float) -> Tuple[np.ndarray, np.ndarray]:
    """Public helper for generating a single labelled frame."""
    return _render_frame(liquid_top, foam_top)
