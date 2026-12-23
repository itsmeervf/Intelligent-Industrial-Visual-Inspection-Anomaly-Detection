"""U-Net autoencoder anomaly detector wrapper (unsupervised)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from ..imaging import gaussian_blur, resize_map, topk_mean
from ..utils import now_iso
from .unet import UNetAutoencoder, count_parameters, reconstruction_anomaly_map

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_images(images: list[np.ndarray], image_size: int, device: torch.device, imagenet: bool = True) -> torch.Tensor:
    """Resize RGB images to (image_size, image_size) → (B, 3, S, S).

    ``imagenet=True`` applies ImageNet mean/std normalisation (used by the supervised models).
    ``imagenet=False`` keeps pixels in [0, 1], matching the sigmoid output of the reconstruction autoencoder.
    """
    batch = np.empty((len(images), image_size, image_size, 3), dtype=np.float32)
    for i, img in enumerate(images):
        if img.shape[0] != image_size or img.shape[1] != image_size:
            img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        batch[i] = img.astype(np.float32) / 255.0
    if imagenet:
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)


class AutoencoderDetector:
    """Loads a trained U-Net autoencoder and scores images with reconstruction error."""

    def __init__(self, checkpoint: dict, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        cfg = checkpoint["config"]
        self.cfg = cfg
        self.image_size = int(cfg["image_size"])
        self.base = int(cfg["base_channels"])
        self.depth = int(cfg.get("depth", 4))
        self.ssim_weight = float(cfg["ssim_weight"])
        self.gaussian_sigma = float(cfg["gaussian_sigma"])
        self.topk_fraction = float(cfg["topk_fraction"])
        self.imagenet = bool(cfg.get("imagenet", True))
        self.skip = bool(cfg.get("skip", True))
        self.calibration: dict = checkpoint.get("calibration", {})
        self.history: list[dict] = checkpoint.get("history", [])
        self.model = UNetAutoencoder(in_channels=3, base=self.base, depth=self.depth, skip=self.skip).to(self.device).eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, smooth: bool = True) -> tuple[float, np.ndarray]:
        """Return (image anomaly score, anomaly map at the original resolution)."""
        h, w = image_rgb.shape[:2]
        x = preprocess_images([image_rgb], self.image_size, self.device, imagenet=self.imagenet)
        recon = self.model(x)
        raw = reconstruction_anomaly_map(x, recon, ssim_weight=self.ssim_weight)[0].cpu().numpy()
        raw = resize_map(raw, (h, w))
        if smooth:
            raw = gaussian_blur(raw, self.gaussian_sigma)
        # excess over the image's own mean error: removes the global brightness/contrast/texture offset
        # that otherwise lets a high-error normal image outrank a defective one.
        score = float(topk_mean(raw, self.topk_fraction) - float(np.mean(raw, dtype=np.float64)))
        return score, raw.astype(np.float32)

    def calibrate(self, calib_images: list[np.ndarray], quantile: float = 0.99) -> dict:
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

    def to_checkpoint(self) -> dict:
        return {
            "kind": "unet_autoencoder",
            "created_at": now_iso(),
            "config": {
                "image_size": self.image_size,
                "base_channels": self.base,
                "depth": self.depth,
                "ssim_weight": self.ssim_weight,
                "gaussian_sigma": self.gaussian_sigma,
                "topk_fraction": self.topk_fraction,
                "score_aggregation": "topk_minus_mean",
                "imagenet": self.imagenet,
                "skip": self.skip,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "calibration": self.calibration,
            "history": self.history,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_checkpoint(), p)

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "AutoencoderDetector":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls(ckpt, device=device)

    def zscore(self, score: float) -> float:
        cal = self.calibration
        return float((score - cal.get("mean", 0.0)) / max(cal.get("std", 1.0), 1e-6))

    def threshold_z(self) -> float:
        cal = self.calibration
        return float((cal.get("threshold", 0.0) - cal.get("mean", 0.0)) / max(cal.get("std", 1.0), 1e-6))
