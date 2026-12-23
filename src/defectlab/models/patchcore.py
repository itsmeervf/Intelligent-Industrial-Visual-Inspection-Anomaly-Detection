"""PatchCore-style unsupervised anomaly detection and localisation.

A frozen ImageNet backbone extracts dense local features (layer2 + layer3,
neighbourhood-averaged). A coreset-subsampled memory bank of *normal* patches
is built from training images; the anomaly score of a test patch is its
nearest-neighbour distance to the bank. Good images stay close to the bank,
defective regions do not, which yields both an image-level score and a
pixel-level anomaly map without ever seeing a defect during fitting.

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly Detection"
(CVPR 2022). This is a compact, dependency-light re-implementation.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from ..imaging import gaussian_blur, topk_mean
from ..utils import now_iso

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BACKBONES = {
    "wide_resnet50_2": (tv_models.wide_resnet50_2, tv_models.Wide_ResNet50_2_Weights.IMAGENET1K_V1),
    "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet18": (tv_models.resnet18, tv_models.ResNet18_Weights.IMAGENET1K_V1),
}


class FeatureExtractor(nn.Module):
    """Frozen backbone returning concatenated intermediate feature maps."""

    def __init__(self, backbone: str = "wide_resnet50_2", layers: tuple[str, ...] | list[str] = ("layer2", "layer3")):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {sorted(BACKBONES)}")
        factory, weights = BACKBONES[backbone]
        net = factory(weights=weights)
        self.layers = list(layers)
        order = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"]
        last = max(order.index(name) for name in self.layers)
        self.stem = nn.ModuleList([getattr(net, name) for name in order[: last + 1]])
        self.stem_names = order[: last + 1]
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs: dict[str, torch.Tensor] = {}
        for name, module in zip(self.stem_names, self.stem):
            x = module(x)
            if name in self.layers:
                outputs[name] = x
        ref = outputs[self.layers[0]]
        feats = []
        for name in self.layers:
            f = outputs[name]
            if f.shape[-2:] != ref.shape[-2:]:
                f = F.interpolate(f, size=ref.shape[-2:], mode="nearest")
            feats.append(f)
        fused = self.pool(torch.cat(feats, dim=1))
        return fused.flatten(2).transpose(1, 2)  # (B, P, C)


def greedy_coreset(feats: torch.Tensor, n: int, seed: int = 42, proj_dim: int = 128) -> torch.Tensor:
    """Greedy k-center selection on randomly projected features (PatchCore)."""
    n = min(int(n), feats.shape[0])
    if n >= feats.shape[0]:
        return torch.arange(feats.shape[0], device=feats.device)
    gen = torch.Generator(device=feats.device).manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=gen, device=feats.device, dtype=feats.dtype)
    proj = proj / math.sqrt(proj_dim)
    x = feats @ proj
    x_norm = (x * x).sum(dim=1)
    center = x.mean(dim=0, keepdim=True)
    min_d = ((x - center) ** 2).sum(dim=1)
    selected = torch.empty(n, dtype=torch.long, device=feats.device)
    cur = int(torch.argmax(min_d))
    for i in range(n):
        selected[i] = cur
        d = (x_norm + x_norm[cur] - 2.0 * (x @ x[cur])).clamp_min_(0.0)
        min_d = torch.minimum(min_d, d)
        cur = int(torch.argmax(min_d))
    return selected


class PatchCoreDetector:
    """Memory-bank anomaly detector with an image score and a pixel anomaly map."""

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: tuple[str, ...] | list[str] = ("layer2", "layer3"),
        image_size: int = 256,
        gaussian_sigma: float = 4.0,
        topk_fraction: float = 0.01,
        coreset_ratio: float = 0.1,
        max_patches: int = 60000,
        seed: int = 42,
        device: torch.device | str = "cpu",
    ) -> None:
        self.backbone_name = backbone
        self.layers = list(layers)
        self.image_size = int(image_size)
        self.gaussian_sigma = float(gaussian_sigma)
        self.topk_fraction = float(topk_fraction)
        self.coreset_ratio = float(coreset_ratio)
        self.max_patches = int(max_patches)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.extractor = FeatureExtractor(backbone, self.layers).to(self.device).eval()
        self.bank: torch.Tensor | None = None  # (M, C) float32 on device
        self.grid_hw: tuple[int, int] | None = None
        self.calibration: dict = {}
        self.fit_info: dict = {}

    # ----------------------------- preprocessing ---------------------------- #
    def _preprocess(self, images: list[np.ndarray]) -> torch.Tensor:
        size = self.image_size
        batch = np.empty((len(images), size, size, 3), dtype=np.float32)
        for i, img in enumerate(images):
            if img.shape[0] != size or img.shape[1] != size:
                img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
            batch[i] = img.astype(np.float32) / 255.0
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(self.device)

    @torch.no_grad()
    def _patches(self, images: list[np.ndarray], batch_size: int = 8) -> torch.Tensor:
        out = []
        for i in range(0, len(images), batch_size):
            batch = self._preprocess(images[i : i + batch_size])
            out.append(self.extractor(batch).cpu())
        return torch.cat(out, dim=0)

    # ---------------------------------- fit --------------------------------- #
    @torch.no_grad()
    def fit(self, bank_images: list[np.ndarray]) -> dict:
        """Build the memory bank from defect-free images only."""
        if not bank_images:
            raise ValueError("fit() needs at least one normal training image")
        self.extractor.eval()
        patches = self._patches(bank_images)
        n_images, n_patches, dim = patches.shape
        grid = math.isqrt(n_patches)
        if grid * grid != n_patches:
            raise RuntimeError(f"feature grid is not square ({n_patches} patches)")
        self.grid_hw = (grid, grid)
        flat = patches.reshape(-1, dim).to(self.device).float()
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        total = flat.shape[0]
        if total > self.max_patches:
            keep = torch.randperm(total, generator=gen)[: self.max_patches].to(self.device)
            candidates = flat[keep]
        else:
            candidates = flat
        n_select = max(16, int(round(candidates.shape[0] * self.coreset_ratio)))
        idx = greedy_coreset(candidates, n_select, seed=self.seed)
        self.bank = candidates[idx].contiguous()
        self.fit_info = {
            "train_images": n_images,
            "patches_extracted": int(total),
            "candidates": int(candidates.shape[0]),
            "bank_size": int(self.bank.shape[0]),
            "feature_dim": int(dim),
            "grid": list(self.grid_hw),
        }
        return self.fit_info

    def calibrate(self, calib_images: list[np.ndarray], quantile: float = 0.99) -> dict:
        """Score held-out normal images; set the anomaly threshold and normalisation stats."""
        scores: list[float] = []
        pixel_samples: list[np.ndarray] = []
        for img in calib_images:
            score, raw = self.predict(img, smooth=True)
            scores.append(score)
            flat = raw.ravel()
            if flat.size > 50000:
                flat = flat[:: max(1, flat.size // 50000)]
            pixel_samples.append(flat.astype(np.float32))
        arr = np.asarray(scores, dtype=np.float32)
        pixels = np.concatenate(pixel_samples) if pixel_samples else np.zeros(1, dtype=np.float32)
        self.calibration = {
            "quantile": float(quantile),
            "threshold": float(np.quantile(arr, quantile)) if arr.size else 0.0,
            "mean": float(arr.mean()) if arr.size else 0.0,
            "std": float(arr.std() + 1e-6) if arr.size else 1.0,
            "calib_scores": arr.tolist(),
            "map_norm": float(np.quantile(pixels, 0.99)) + 1e-6,
            "pixel_quantile": 0.99,
        }
        return self.calibration

    # ------------------------------- inference ------------------------------ #
    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, smooth: bool = True) -> tuple[float, np.ndarray]:
        """Return (image anomaly score, pixel anomaly map at the original resolution)."""
        if self.bank is None:
            raise RuntimeError("PatchCore model is not fitted/loaded")
        h, w = image_rgb.shape[:2]
        patches = self._patches([image_rgb])[0].to(self.device).float()  # (P, C)
        bank = self.bank
        bank_norm = (bank * bank).sum(dim=1)
        p_norm = (patches * patches).sum(dim=1, keepdim=True)
        # squared euclidean distances, chunked over the bank to bound memory
        best: torch.Tensor | None = None
        chunk = 8192
        for start in range(0, bank.shape[0], chunk):
            b = bank[start : start + chunk]
            d2 = p_norm + bank_norm[start : start + chunk][None, :] - 2.0 * (patches @ b.T)
            cur = d2.min(dim=1).values
            best = cur if best is None else torch.minimum(best, cur)
        nn_d2 = best.clamp_min_(0.0)
        grid_h, grid_w = self.grid_hw or (int(round(math.sqrt(patches.shape[0]))),) * 2
        grid = nn_d2.reshape(grid_h, grid_w)[None, None]
        up = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        raw = np.sqrt(np.clip(up.cpu().numpy().astype(np.float32), 0.0, None))
        if smooth:
            raw = gaussian_blur(raw, self.gaussian_sigma)
        score = topk_mean(raw, self.topk_fraction)
        return score, raw

    # ------------------------------- persistence ---------------------------- #
    def to_checkpoint(self) -> dict:
        if self.bank is None:
            raise RuntimeError("Nothing to save: model has no memory bank")
        return {
            "kind": "patchcore",
            "created_at": now_iso(),
            "config": {
                "backbone": self.backbone_name,
                "layers": self.layers,
                "image_size": self.image_size,
                "gaussian_sigma": self.gaussian_sigma,
                "topk_fraction": self.topk_fraction,
                "coreset_ratio": self.coreset_ratio,
                "max_patches": self.max_patches,
                "seed": self.seed,
            },
            "grid_hw": list(self.grid_hw or (0, 0)),
            "bank": self.bank.detach().cpu().float(),
            "calibration": self.calibration,
            "fit_info": self.fit_info,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_checkpoint(), p)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "PatchCoreDetector":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            backbone=cfg["backbone"],
            layers=cfg["layers"],
            image_size=cfg["image_size"],
            gaussian_sigma=cfg["gaussian_sigma"],
            topk_fraction=cfg["topk_fraction"],
            coreset_ratio=cfg.get("coreset_ratio", 0.1),
            max_patches=cfg.get("max_patches", 60000),
            seed=cfg.get("seed", 42),
            device=device,
        )
        model.bank = ckpt["bank"].to(model.device).float()
        gh, gw = ckpt.get("grid_hw") or (0, 0)
        model.grid_hw = (int(gh), int(gw)) if gh and gw else None
        model.calibration = ckpt.get("calibration", {})
        model.fit_info = ckpt.get("fit_info", {})
        return model

    def zscore(self, score: float) -> float:
        return float((score - self.calibration.get("mean", 0.0)) / max(self.calibration.get("std", 1.0), 1e-6))

    def threshold_z(self) -> float:
        return float(
            (self.calibration.get("threshold", 0.0) - self.calibration.get("mean", 0.0))
            / max(self.calibration.get("std", 1.0), 1e-6)
        )
