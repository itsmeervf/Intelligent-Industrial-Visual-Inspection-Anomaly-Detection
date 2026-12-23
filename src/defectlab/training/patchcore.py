"""Fit the PatchCore memory bank per category (no gradient training required)."""
from __future__ import annotations

import time

import numpy as np
import torch

from ..config import artifacts_dir
from ..data.dataset import load_rgb_np
from ..data.index import list_train_good
from ..models.patchcore import PatchCoreDetector
from ..utils import ensure_dir, save_json


def patchcore_checkpoint_path(cfg: dict, cat: str):
    return artifacts_dir(cfg) / "anomaly" / "patchcore" / f"{cat}.pt"


def _category_seed(seed: int, cat: str) -> int:
    return (int(seed) + sum((i + 1) * ord(ch) for i, ch in enumerate(cat))) % (2**31 - 1)


def fit_patchcore(cfg: dict, cat: str, device: torch.device, verbose: bool = True) -> dict:
    """Build the normal-patch memory bank from ``train/good`` and calibrate on a held-out subset."""
    pc = cfg["anomaly"]["patchcore"]
    seed = _category_seed(cfg["seed"], cat)
    paths = list_train_good(cfg, cat)
    if len(paths) < 8:
        raise RuntimeError(f"Not enough training images for category '{cat}' ({len(paths)}). Run the download step first.")
    images = [load_rgb_np(p) for p in paths]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(images))
    n_bank = int(round(len(images) * float(pc["bank_fraction"])))
    n_bank = max(4, min(n_bank, len(images) - 4))
    bank_images = [images[int(i)] for i in perm[:n_bank]]
    calib_images = [images[int(i)] for i in perm[n_bank:]]

    detector = PatchCoreDetector(
        backbone=pc["backbone"],
        layers=pc["layers"],
        image_size=int(pc["image_size"]),
        gaussian_sigma=float(pc["gaussian_sigma"]),
        topk_fraction=float(pc["topk_fraction"]),
        coreset_ratio=float(pc["coreset_ratio"]),
        max_patches=int(pc["max_patches"]),
        seed=seed,
        device=device,
    )
    t0 = time.perf_counter()
    fit_info = detector.fit(bank_images)
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    cal = detector.calibrate(calib_images, quantile=float(pc["threshold_quantile"]))
    t_cal = time.perf_counter() - t1

    out = patchcore_checkpoint_path(cfg, cat)
    ensure_dir(out.parent)
    ckpt = detector.to_checkpoint()
    ckpt["training"] = {
        "fit_images": len(bank_images),
        "calib_images": len(calib_images),
        "fit_seconds": round(t_fit, 2),
        "calibrate_seconds": round(t_cal, 2),
    }
    torch.save(ckpt, out)
    save_json(artifacts_dir(cfg) / "logs" / f"patchcore_{cat}.json", {"fit": fit_info, "training": ckpt["training"], "calibration": cal})
    if verbose:
        print(
            f"[patchcore:{cat}] bank={fit_info['bank_size']} patches (from {fit_info['patches_extracted']}) | "
            f"calib={len(calib_images)} imgs | threshold={cal['threshold']:.4f} (z={detector.threshold_z():.2f}) | "
            f"{t_fit + t_cal:.0f}s -> {out.name}"
        )
    return {"path": str(out), "fit": fit_info, "training": ckpt["training"], "calibration": cal}
