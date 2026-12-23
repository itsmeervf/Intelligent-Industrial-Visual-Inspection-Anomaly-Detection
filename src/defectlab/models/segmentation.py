"""Supervised U-Net segmentation predictor."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..imaging import min_area_px
from .autoencoder import preprocess_images
from .unet import UNet, count_parameters


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.max() == 0 or min_area <= 1:
        return m.astype(bool)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m, dtype=np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 1
    return out.astype(bool)


class SegmentationPredictor:
    """Loads ``unet_best.pt`` and produces probability maps + binary masks.

    Checkpoints trained on native-resolution crops (``config["tiled"] == True``) are applied with
    sliding-window tiling (tile = training crop size, 50 % overlap, averaged probabilities) so small
    defects keep their native resolution at inference time.
    """

    def __init__(self, checkpoint_path: str | Path, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.cfg = cfg
        self.image_size = int(cfg["image_size"])
        self.base = int(cfg["base_channels"])
        self.depth = int(cfg.get("depth", 4))
        self.threshold = float(cfg.get("threshold", 0.5))
        self.min_area_ratio = float(cfg.get("min_area_ratio", 0.0002))
        self.tiled = bool(cfg.get("tiled", False))
        self.metrics = ckpt.get("metrics", {})
        self.model = UNet(in_channels=3, out_channels=1, base=self.base, depth=self.depth).to(self.device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def _prob_batch(self, tiles: list[np.ndarray]) -> np.ndarray:
        x = preprocess_images(tiles, self.image_size, self.device)
        logits = self.model(x)
        return torch.sigmoid(logits)[:, 0].cpu().numpy().astype(np.float32)

    @staticmethod
    def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
        if length <= tile:
            return [0]
        starts = list(range(0, length - tile + 1, stride))
        if starts[-1] != length - tile:
            starts.append(length - tile)
        return starts

    @torch.no_grad()
    def predict_prob(self, image_rgb: np.ndarray, tiled: bool | None = None) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        tile = self.image_size
        use_tiled = self.tiled if tiled is None else bool(tiled)
        if not use_tiled or h <= tile or w <= tile:
            prob = self._prob_batch([image_rgb])[0]
            if (h, w) != prob.shape:
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            return prob
        stride = max(1, tile // 2)
        ys = self._tile_starts(h, tile, stride)
        xs = self._tile_starts(w, tile, stride)
        coords = [(y, x) for y in ys for x in xs]
        acc = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        batch_size = 8
        for b in range(0, len(coords), batch_size):
            chunk = coords[b : b + batch_size]
            probs = self._prob_batch([image_rgb[y : y + tile, x : x + tile] for y, x in chunk])
            for (y, x), p in zip(chunk, probs):
                acc[y : y + tile, x : x + tile] += p
                cnt[y : y + tile, x : x + tile] += 1.0
        return acc / np.maximum(cnt, 1.0)

    def predict(self, image_rgb: np.ndarray, threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (probability map at original size, binary mask after small-component removal)."""
        prob = self.predict_prob(image_rgb)
        thr = self.threshold if threshold is None else float(threshold)
        mask = prob >= thr
        mask = remove_small_components(mask, min_area_px(prob.shape[:2], self.min_area_ratio))
        return prob, mask
