"""Shared pytest fixtures: a tiny synthetic MVTec-AD-style dataset and an isolated config."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from defectlab.config import load_config

CATEGORY = "widget"
DEFECTS = ("crack", "stain")


def _paint(img: np.ndarray, defect: str | None, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    out = img.copy()
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    h, w = mask.shape
    if defect is not None:
        if defect == "crack":
            y = int(rng.integers(h // 4, 3 * h // 4))
            x0, x1 = int(w * 0.3), int(w * 0.7)
            out[y : y + 4, x0:x1] = 20
            mask[y : y + 4, x0:x1] = 1
        else:
            cy, cx = int(rng.integers(h // 4, 3 * h // 4)), int(rng.integers(w // 4, 3 * w // 4))
            out[cy - 5 : cy + 5, cx - 5 : cx + 5] = (230, 40, 40)
            mask[cy - 5 : cy + 5, cx - 5 : cx + 5] = 1
    return out, mask


def _save(path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """Create a miniature dataset in official MVTec layout; returns its root path."""
    root = tmp_path_factory.mktemp("mvtec_tiny")
    rng = np.random.default_rng(7)
    size = 64
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.stack(
        [
            (120 + 30 * np.sin(xx / 7.0)).astype(np.uint8),
            (110 + 25 * np.cos(yy / 9.0)).astype(np.uint8),
            np.full((size, size), 140, dtype=np.uint8),
        ],
        axis=-1,
    )
    cdir = root / CATEGORY
    for i in range(14):
        noise = rng.integers(-6, 7, size=(size, size, 3))
        img = np.clip(base.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        _save(cdir / "train" / "good" / f"{i:03d}.png", img)
    for i in range(4):
        noise = rng.integers(-6, 7, size=(size, size, 3))
        img = np.clip(base.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        _save(cdir / "test" / "good" / f"{i:03d}.png", img)
    for d_i, defect in enumerate(DEFECTS):
        for i in range(6):
            noise = rng.integers(-6, 7, size=(size, size, 3))
            img = np.clip(base.astype(np.int32) + noise, 0, 255).astype(np.uint8)
            out, mask = _paint(img, defect, rng)
            _save(cdir / "test" / defect / f"{d_i}{i:02d}.png", out)
            _save(cdir / "ground_truth" / defect / f"{d_i}{i:02d}_mask.png", mask * 255)
    return root


@pytest.fixture()
def tiny_cfg(tiny_dataset, tmp_path):
    """Config pointing at the tiny dataset with tmp artifact/result directories."""
    cfg = load_config()
    cfg = {**cfg}
    cfg["data"] = {**cfg["data"], "root": str(tiny_dataset), "categories": [CATEGORY]}
    cfg["data"]["split"] = {**cfg["data"]["split"], "seed": 42}
    cfg["runtime"] = {
        **cfg["runtime"],
        "device": "cpu",
        "num_workers": 0,
        "artifacts_dir": str(tmp_path / "artifacts"),
        "results_dir": str(tmp_path / "results"),
    }
    cfg["anomaly"] = {
        **cfg["anomaly"],
        "patchcore": {**cfg["anomaly"]["patchcore"], "backbone": "resnet18", "image_size": 64, "max_patches": 400, "coreset_ratio": 0.25},
        "autoencoder": {**cfg["anomaly"]["autoencoder"], "image_size": 64, "base_channels": 8, "epochs": 2, "batch_size": 4},
    }
    cfg["segmentation"] = {**cfg["segmentation"], "image_size": 64, "base_channels": 8, "epochs": 1, "batch_size": 2}
    cfg["detection"] = {**cfg["detection"], "imgsz": 64, "epochs": 1, "batch": 2}
    return cfg
