"""Unsupervised training of the per-category U-Net autoencoder anomaly detector."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import artifacts_dir
from ..data.dataset import GoodImageDataset, load_rgb_np
from ..data.index import list_train_good
from ..models.autoencoder import AutoencoderDetector
from ..models.unet import UNetAutoencoder, count_parameters, ssim_loss
from ..utils import ensure_dir, save_json, seed_everything


def autoencoder_checkpoint_path(cfg: dict, cat: str):
    return artifacts_dir(cfg) / "anomaly" / "autoencoder" / f"{cat}.pt"


def _category_seed(seed: int, cat: str) -> int:
    return (int(seed) + sum((i + 1) * ord(ch) for i, ch in enumerate(cat))) % (2**31 - 1)


def recalibrate_autoencoder(cfg: dict, cat: str, device: torch.device, verbose: bool = True) -> dict:
    """Recompute score statistics / threshold / map normalisation of a trained autoencoder without retraining."""
    ac = cfg["anomaly"]["autoencoder"]
    seed = _category_seed(cfg["seed"], cat)
    paths = list_train_good(cfg, cat)
    images = [load_rgb_np(p) for p in paths]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(images))
    n_calib = max(4, int(round(len(images) * float(ac["calib_fraction"]))))
    n_calib = min(n_calib, len(images) - 4)
    calib_images = [images[int(i)] for i in perm[:n_calib]]
    out = autoencoder_checkpoint_path(cfg, cat)
    ckpt = torch.load(out, map_location="cpu", weights_only=False)
    detector = AutoencoderDetector(ckpt, device=device)
    detector.calibrate(calib_images, quantile=float(ac["threshold_quantile"]))
    payload = detector.to_checkpoint()
    payload["history"] = ckpt.get("history", detector.history)
    payload["training"] = ckpt.get("training", {})
    payload["config"]["trained_at"] = ckpt.get("config", {}).get("trained_at")
    torch.save(payload, out)
    save_json(
        artifacts_dir(cfg) / "logs" / f"ae_{cat}.json",
        payload["training"] | {"history": payload["history"], "calibration": detector.calibration},
    )
    cal = detector.calibration
    if verbose:
        print(f"[ae:{cat}] recalibrated on {len(calib_images)} images | threshold={cal['threshold']:.5f} | mean={cal['mean']:.5f} | std={cal['std']:.5f}")
    return {"path": str(out), "calibration": cal}


def train_autoencoder(
    cfg: dict,
    cat: str,
    device: torch.device,
    epochs: int | None = None,
    verbose: bool = True,
) -> dict:
    """Train a U-Net autoencoder on ``train/good`` of one category and calibrate its threshold."""
    ac = cfg["anomaly"]["autoencoder"]
    epochs = int(epochs if epochs is not None else ac["epochs"])
    seed = _category_seed(cfg["seed"], cat)
    seed_everything(seed)

    paths = list_train_good(cfg, cat)
    if len(paths) < 8:
        raise RuntimeError(f"Not enough training images for category '{cat}' ({len(paths)}). Run the download step first.")
    images = [load_rgb_np(p) for p in paths]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(images))
    n_calib = max(4, int(round(len(images) * float(ac["calib_fraction"]))))
    n_calib = min(n_calib, len(images) - 4)
    calib_idx, fit_idx = perm[:n_calib], perm[n_calib:]
    fit_images = [images[int(i)] for i in fit_idx]
    calib_images = [images[int(i)] for i in calib_idx]

    ds = GoodImageDataset(fit_images, image_size=int(ac["image_size"]), augment=True, seed=seed, imagenet=False)
    # images are already in memory; loading in the main process avoids Windows worker spawn overhead per epoch
    loader = DataLoader(
        ds, batch_size=int(ac["batch_size"]), shuffle=True, num_workers=0, drop_last=False, pin_memory=(device.type == "cuda")
    )

    model = UNetAutoencoder(in_channels=3, base=int(ac["base_channels"]), depth=4, skip=False).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(ac["lr"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(ac["lr"]) * 0.02)
    ssim_w = float(ac["ssim_weight"])

    history: list[dict] = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, run_l1, run_struct, n = 0.0, 0.0, 0.0, 0
        for x in loader:
            x = x.to(device, non_blocking=True)
            recon = model(x)
            l1 = F.l1_loss(recon, x)
            struct = ssim_loss(x, recon)
            loss = l1 + ssim_w * struct
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bs = x.shape[0]
            run_loss += float(loss.item()) * bs
            run_l1 += float(l1.item()) * bs
            run_struct += float(struct.item()) * bs
            n += bs
        scheduler.step()
        rec = {
            "epoch": epoch,
            "loss": run_loss / max(n, 1),
            "l1": run_l1 / max(n, 1),
            "ssim_loss": run_struct / max(n, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(rec)
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            print(
                f"[ae:{cat}] epoch {epoch:3d}/{epochs} loss={rec['loss']:.4f} l1={rec['l1']:.4f} "
                f"ssim_loss={rec['ssim_loss']:.4f} ({time.perf_counter() - t0:.0f}s)"
            )

    model.eval()
    ckpt = {
        "kind": "unet_autoencoder",
        "config": {
            "image_size": int(ac["image_size"]),
            "base_channels": int(ac["base_channels"]),
            "depth": 4,
            "ssim_weight": ssim_w,
            "gaussian_sigma": float(ac["gaussian_sigma"]),
            "topk_fraction": float(ac["topk_fraction"]),
            "score_aggregation": "topk_minus_mean",
            "imagenet": False,
            "skip": False,
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "calibration": {},
        "history": history,
    }
    detector = AutoencoderDetector(ckpt, device=device)
    detector.calibrate(calib_images, quantile=float(ac["threshold_quantile"]))
    detector.history = history
    detector.cfg = {**detector.cfg, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = autoencoder_checkpoint_path(cfg, cat)
    ensure_dir(out.parent)
    # keep the full training config alongside the architecture config
    payload = detector.to_checkpoint()
    payload["config"].update({"trained_at": detector.cfg["trained_at"]})
    payload["training"] = {
        "epochs": epochs,
        "batch_size": int(ac["batch_size"]),
        "lr": float(ac["lr"]),
        "fit_images": len(fit_images),
        "calib_images": len(calib_images),
        "num_parameters": count_parameters(model),
        "train_seconds": round(time.perf_counter() - t0, 1),
        "final_loss": history[-1]["loss"] if history else None,
    }
    torch.save(payload, out)
    save_json(artifacts_dir(cfg) / "logs" / f"ae_{cat}.json", payload["training"] | {"history": history, "calibration": detector.calibration})
    cal = detector.calibration
    print(
        f"[ae:{cat}] saved -> {out.name} | calib images={len(cal['calib_scores'])} | "
        f"threshold={cal['threshold']:.5f} | params={payload['training']['num_parameters']:,}"
    )
    return {"path": str(out), "training": payload["training"], "calibration": cal}
