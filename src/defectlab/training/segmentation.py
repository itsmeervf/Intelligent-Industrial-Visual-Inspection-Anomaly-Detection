"""Supervised training of the joint defect-segmentation U-Net."""
from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import artifacts_dir, categories as cfg_categories, data_root
from ..data.dataset import SupervisedSegDataset, load_mask_np, load_rgb_np
from ..data.index import load_splits
from ..imaging import min_area_px
from ..models.unet import UNet, count_parameters
from ..utils import ensure_dir, load_json, now_iso, save_json, seed_everything


def seg_checkpoint_path(cfg: dict):
    return artifacts_dir(cfg) / "segmentation" / "unet_best.pt"


def seg_history_path(cfg: dict):
    return artifacts_dir(cfg) / "logs" / "unet_history.json"


def seg_last_path(cfg: dict):
    """Rolling checkpoint written during training so an interrupted run can be resumed."""
    return artifacts_dir(cfg) / "segmentation" / "unet_last.pt"


def hard_examples_path(cfg: dict):
    return artifacts_dir(cfg) / "logs" / "unet_hard_examples.json"


def finetuned_checkpoint_path(cfg: dict):
    return artifacts_dir(cfg) / "segmentation" / "unet_ft.pt"


def finetuned_history_path(cfg: dict):
    return artifacts_dir(cfg) / "logs" / "unet_ft_history.json"


def _split_signature(split: dict, cats: list[str]) -> dict:
    return {c: {k: len(v) for k, v in split["categories"][c].items()} for c in cats}


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, pos_weight: float = 3.0) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)]))
        self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        return self.bce_weight * bce + self.dice_weight * (1.0 - dice.mean())


def collect_items(split: dict, cats: list[str], parts: tuple[str, ...]) -> list[dict]:
    items: list[dict] = []
    for cat in cats:
        for part in parts:
            items.extend(split["categories"][cat][part])
    return items


@torch.no_grad()
def validate_unet(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool, threshold: float = 0.5
) -> dict:
    """Defect Dice on defective images and predicted-positive ratio on good images."""
    model.eval()
    defect_dices: list[float] = []
    good_pos_ratio: list[float] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
            logits = model(x)
        pred = torch.sigmoid(logits.float()) >= threshold
        target = y >= 0.5
        inter = (pred & target).sum(dim=(1, 2, 3)).float()
        p_sum = pred.sum(dim=(1, 2, 3)).float()
        t_sum = target.sum(dim=(1, 2, 3)).float()
        has_defect = t_sum > 0
        dice = (2.0 * inter + 1e-6) / (p_sum + t_sum + 1e-6)
        if has_defect.any():
            defect_dices.extend(dice[has_defect].tolist())
        if (~has_defect).any():
            ratio = p_sum[~has_defect] / float(pred[0].numel())
            good_pos_ratio.extend(ratio.tolist())
    mean_dice = float(np.mean(defect_dices)) if defect_dices else 0.0
    mean_good_pos = float(np.mean(good_pos_ratio)) if good_pos_ratio else 0.0
    return {
        "defect_dice": mean_dice,
        "good_pos_ratio": mean_good_pos,
        "score": mean_dice - mean_good_pos,
        "n_defect": len(defect_dices),
        "n_good": len(good_pos_ratio),
    }


def train_unet(
    cfg: dict,
    device: torch.device,
    epochs: int | None = None,
    cats: list[str] | None = None,
    image_size: int | None = None,
    batch_size: int | None = None,
    resume: bool = False,
    verbose: bool = True,
) -> dict:
    """Train the supervised U-Net on the labelled split and save the best checkpoint."""
    sc = cfg["segmentation"]
    cats = list(cats or cfg_categories(cfg))
    epochs = int(epochs if epochs is not None else sc["epochs"])
    size = int(image_size if image_size is not None else sc["image_size"])
    bs = int(batch_size if batch_size is not None else sc["batch_size"])
    seed = int(cfg["seed"])
    seed_everything(seed)

    split = load_splits(cfg)
    root = data_root(cfg)
    train_items = collect_items(split, cats, ("train", "good_train"))
    val_items = collect_items(split, cats, ("val", "good_val"))
    if not train_items or not val_items:
        raise RuntimeError("Supervised split is empty. Check the dataset download and split settings.")

    # native-resolution crops: small defects (capsule, screw) stay at full resolution instead of being
    # shrunk by a whole-image resize; inference tiles the image accordingly (SegmentationPredictor).
    train_ds = SupervisedSegDataset(train_items, root, image_size=size, train=True, seed=seed, crop_mode=True)
    val_ds = SupervisedSegDataset(val_items, root, image_size=size, train=False, seed=seed, crop_mode=True)
    workers = int(cfg["runtime"]["num_workers"])
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=(device.type == "cuda"),
        drop_last=False, persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"),
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )

    model = UNet(in_channels=3, out_channels=1, base=int(sc["base_channels"]), depth=4).to(device)
    n_params = count_parameters(model)
    criterion = BCEDiceLoss(sc["bce_weight"], sc["dice_weight"], sc["pos_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(sc["lr"]), weight_decay=float(sc["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(sc["lr"]) * 0.02)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    base_lr = float(sc["lr"])
    patience = int(sc["patience"])

    # ---- resume support: rolling model checkpoint written during training ---- #
    signature = _split_signature(split, cats)
    arch_config = {
        "image_size": size,
        "base_channels": int(sc["base_channels"]),
        "depth": 4,
        "threshold": 0.5,
        "min_area_ratio": float(sc["min_area_ratio"]),
        "crop_mode": True,
        "tiled": True,
        "categories": cats,
    }
    history: list[dict] = []
    best_score, best_epoch, bad_epochs = -1e9, 0, 0
    best_state: dict | None = None
    best_val: dict = {}
    start_epoch = 1
    last_path = seg_last_path(cfg)
    best_path = seg_checkpoint_path(cfg)
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        if ckpt.get("config") == arch_config and ckpt.get("split_signature") == signature:
            model.load_state_dict(ckpt["state_dict"])
            history = list(ckpt.get("history", []))
            best_score = float(ckpt.get("best_score", -1e9))
            best_epoch = int(ckpt.get("best_epoch", 0))
            best_val = dict(ckpt.get("best_val", {}))
            bad_epochs = int(ckpt.get("bad_epochs", 0))
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            scheduler.last_epoch = start_epoch - 2  # continue the cosine schedule where it stopped
            print(
                f"[unet] resume from epoch {start_epoch} (last saved epoch {start_epoch - 1}; best epoch {best_epoch}, "
                f"score {best_score:.4f}); optimizer state is re-initialised"
            )
        else:
            print("[unet] resume checkpoint does not match the current config/split; starting fresh")
    if best_epoch > 0 and best_path.exists():
        b = torch.load(best_path, map_location="cpu", weights_only=False)
        if b.get("config") == arch_config and b.get("split_signature") == signature:
            best_state = b["state_dict"]
            best_val = b.get("metrics", {}).get("best_val", best_val)

    print(
        f"[unet] train={len(train_items)} val={len(val_items)} images | crop/tile={size} batch={bs} epochs={epochs} | "
        f"params={n_params:,} | amp={use_amp} | categories={cats}"
    )
    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            run_loss += float(loss.item()) * x.shape[0]
            n_seen += x.shape[0]
        scheduler.step()
        val = validate_unet(model, val_loader, device, use_amp)
        rec = {
            "epoch": epoch,
            "train_loss": run_loss / max(n_seen, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "val_defect_dice": val["defect_dice"],
            "val_good_pos_ratio": val["good_pos_ratio"],
            "val_score": val["score"],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        improved = val["score"] > best_score + 1e-4
        if improved:
            best_score, best_epoch, bad_epochs = val["score"], epoch, 0
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "kind": "unet_segmentation",
                    "config": arch_config,
                    "state_dict": best_state,
                    "metrics": {"best_val": best_val, "best_epoch": best_epoch, "num_parameters": n_params},
                    "training": {"epochs_planned": epochs, "batch_size": bs, "lr": base_lr, "train_images": len(train_items),
                                 "val_images": len(val_items), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    "split_signature": signature,
                },
                best_path,
            )
        else:
            bad_epochs += 1
        # rolling checkpoint + history so an interrupted run can resume with --resume
        save_json(seg_history_path(cfg), {"best_epoch": best_epoch, "best_val": best_val, "history": history})
        if epoch % 2 == 0 or epoch == epochs:
            torch.save(
                {
                    "kind": "unet_segmentation",
                    "config": arch_config,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "best_val": best_val,
                    "bad_epochs": bad_epochs,
                    "history": history,
                    "split_signature": signature,
                },
                last_path,
            )
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved):
            flag = " *" if improved else ""
            print(
                f"[unet] epoch {epoch:3d}/{epochs} loss={rec['train_loss']:.4f} "
                f"val_dice={val['defect_dice']:.4f} val_good_fp={val['good_pos_ratio']:.5f} "
                f"score={val['score']:.4f} ({rec['seconds']:.0f}s){flag}"
            )
        # stop early only after a minimum number of epochs so short runs still learn
        if bad_epochs >= patience and epoch >= 20:
            print(f"[unet] early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    if best_state is None:
        raise RuntimeError("No best checkpoint available to save. Run again without --resume.")
    assert best_state is not None
    model.load_state_dict(best_state)
    out = seg_checkpoint_path(cfg)
    ensure_dir(out.parent)
    payload = {
        "kind": "unet_segmentation",
        "config": arch_config,
        "state_dict": best_state,
        "metrics": {"best_val": best_val, "best_epoch": best_epoch, "num_parameters": n_params},
        "training": {
            "epochs_planned": epochs,
            "epochs_run": len(history),
            "batch_size": bs,
            "lr": base_lr,
            "weight_decay": float(sc["weight_decay"]),
            "pos_weight": float(sc["pos_weight"]),
            "train_images": len(train_items),
            "val_images": len(val_items),
            "train_seconds": round(time.perf_counter() - t0, 1),
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "split_signature": signature,
    }
    torch.save(payload, out)
    save_json(seg_history_path(cfg), {"best_epoch": best_epoch, "best_val": best_val, "history": history})
    print(
        f"[unet] best epoch {best_epoch} | val_dice={best_val['defect_dice']:.4f} | "
        f"val_good_fp={best_val['good_pos_ratio']:.5f} | saved -> {out}"
    )
    return {"path": str(out), "best_epoch": best_epoch, "best_val": best_val, "training": payload["training"]}


# --------------------------------------------------------------------------- #
# Hard-example mining and fine-tuning
# --------------------------------------------------------------------------- #

@torch.no_grad()
def mine_hard_examples(
    cfg: dict,
    device: torch.device,
    cats: list[str] | None = None,
    n_good_per_cat: int = 18,
    n_defect_per_cat: int = 20,
    max_neg_per_image: int = 2,
    max_pos_per_image: int = 2,
    verbose: bool = True,
) -> dict:
    """Find crops that the current U-Net gets wrong, using training-split images only.

    * **Hard negatives**: normal training images where the model predicts a false-positive component;
      the crop is centred on that component (empty mask). These suppress the periphery false positives
      (bottle rim reflections, screw thread ridges, capsule seam) that whole-image tiled inference exposes
      but centre-crop validation does not.
    * **Hard positives**: labelled training defects that the model misses (per-component recall < 0.35);
      the crop is centred on the missed defect component so small defects are seen more often.
    """
    from ..models.segmentation import SegmentationPredictor, remove_small_components

    split = load_splits(cfg)
    root = data_root(cfg)
    cats = list(cats or cfg_categories(cfg))
    seg = SegmentationPredictor(seg_checkpoint_path(cfg), device=device)
    rng = np.random.default_rng(int(cfg["seed"]))
    examples: list[dict] = []
    counts: dict[str, dict[str, int]] = {}
    for cat in cats:
        c = split["categories"][cat]
        n_neg = n_pos = 0
        # ---- hard negatives from defect-free training images ---- #
        idx = rng.choice(len(c["good_train"]), size=min(n_good_per_cat, len(c["good_train"])), replace=False)
        for i in sorted(int(v) for v in idx):
            item = c["good_train"][i]
            img = load_rgb_np(root / item["image"])
            prob = seg.predict_prob(img)
            pred = remove_small_components(prob >= seg.threshold, min_area_px(prob.shape, seg.min_area_ratio))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
            comps = sorted(range(1, n), key=lambda k: -stats[k, cv2.CC_STAT_AREA])[:max_neg_per_image]
            for k in comps:
                ys, xs = np.nonzero(lab == k)
                j = int(rng.integers(0, len(ys)))
                examples.append(
                    {
                        "image": item["image"],
                        "mask": None,
                        "defect": "good",
                        "category": cat,
                        "kind": "hard_negative",
                        "crop": [int(ys[j]), int(xs[j])],
                    }
                )
                n_neg += 1
        # ---- hard positives: missed labelled defects ---- #
        idx = rng.choice(len(c["train"]), size=min(n_defect_per_cat, len(c["train"])), replace=False)
        for i in sorted(int(v) for v in idx):
            item = c["train"][i]
            img = load_rgb_np(root / item["image"])
            gt = load_mask_np(root / item["mask"])
            prob = seg.predict_prob(img)
            pred = remove_small_components(prob >= seg.threshold, min_area_px(prob.shape, seg.min_area_ratio))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
            missed: list[tuple[int, int, int]] = []
            for k in range(1, n):
                area = int(stats[k, cv2.CC_STAT_AREA])
                if area < 20:
                    continue
                comp = lab == k
                recall = float((pred & comp).sum()) / float(area)
                if recall < 0.35:
                    ys, xs = np.nonzero(comp)
                    j = int(rng.integers(0, len(ys)))
                    missed.append((area, int(ys[j]), int(xs[j])))
            missed.sort(reverse=True)
            for _, cy, cx in missed[:max_pos_per_image]:
                examples.append(
                    {
                        "image": item["image"],
                        "mask": item["mask"],
                        "defect": item["defect"],
                        "category": cat,
                        "kind": "hard_positive",
                        "crop": [cy, cx],
                    }
                )
                n_pos += 1
        counts[cat] = {"hard_negative": n_neg, "hard_positive": n_pos}
        if verbose:
            print(f"[mine] {cat:10s} hard_negatives={n_neg:3d} hard_positives={n_pos:3d}")

    payload = {
        "generated_at": now_iso(),
        "checkpoint": str(seg_checkpoint_path(cfg)),
        "counts": counts,
        "n_examples": len(examples),
        "examples": examples,
    }
    save_json(hard_examples_path(cfg), payload)
    if verbose:
        print(f"[mine] {len(examples)} hard examples -> {hard_examples_path(cfg)}")
    return payload


def finetune_unet(
    cfg: dict,
    device: torch.device,
    epochs: int = 8,
    lr: float = 5e-5,
    repeat_negatives: int = 4,
    repeat_positives: int = 2,
    batch_size: int | None = None,
    cats: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Fine-tune ``unet_best.pt`` on its own mistakes (hard negatives + missed defects).

    The candidate is written to ``artifacts/segmentation/unet_ft.pt`` (never over the base checkpoint);
    ``scripts/compare_unet.py`` compares both on full-image tiled validation before one is promoted.
    """
    sc = cfg["segmentation"]
    cats = list(cats or cfg_categories(cfg))
    bs = int(batch_size if batch_size is not None else sc["batch_size"])
    seed = int(cfg["seed"])
    seed_everything(seed)
    base_path = seg_checkpoint_path(cfg)
    if not base_path.exists():
        raise RuntimeError(f"Base checkpoint not found: {base_path}. Run train-unet first.")
    hard = load_json(hard_examples_path(cfg), default=None)
    if not hard or not hard.get("examples"):
        hard = mine_hard_examples(cfg, device, cats=cats, verbose=verbose)

    split = load_splits(cfg)
    root = data_root(cfg)
    val_items = collect_items(split, cats, ("val", "good_val"))
    base_items = collect_items(split, cats, ("train", "good_train"))
    examples = [e for e in hard["examples"] if e.get("category") in cats]
    negatives = [e for e in examples if e["kind"] == "hard_negative"]
    positives = [e for e in examples if e["kind"] == "hard_positive"]
    train_items = base_items + negatives * max(1, int(repeat_negatives)) + positives * max(1, int(repeat_positives))
    if not train_items or not val_items:
        raise RuntimeError("Supervised split is empty. Check the dataset download and split settings.")

    size = int(sc["image_size"])
    train_ds = SupervisedSegDataset(train_items, root, image_size=size, train=True, seed=seed, crop_mode=True)
    val_ds = SupervisedSegDataset(val_items, root, image_size=size, train=False, seed=seed, crop_mode=True)
    workers = int(cfg["runtime"]["num_workers"])
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=workers, pin_memory=(device.type == "cuda"),
        drop_last=False, persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"),
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )

    base = torch.load(base_path, map_location="cpu", weights_only=False)
    arch_config = dict(base["config"])
    model = UNet(in_channels=3, out_channels=1, base=int(arch_config["base_channels"]), depth=int(arch_config.get("depth", 4))).to(device)
    model.load_state_dict(base["state_dict"])
    n_params = count_parameters(model)
    criterion = BCEDiceLoss(sc["bce_weight"], sc["dice_weight"], sc["pos_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(sc["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=float(lr) * 0.02)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    out = finetuned_checkpoint_path(cfg)
    history: list[dict] = []
    best_score, best_epoch, best_state, best_val = -1e9, 0, None, {}
    print(
        f"[unet-ft] base={base_path.name} | train={len(train_items)} ({len(base_items)} base + "
        f"{len(negatives)}x{repeat_negatives} hard-neg + {len(positives)}x{repeat_positives} hard-pos) "
        f"| val={len(val_items)} | epochs={epochs} lr={lr:g} | params={n_params:,}"
    )
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            run_loss += float(loss.item()) * x.shape[0]
            n_seen += x.shape[0]
        scheduler.step()
        val = validate_unet(model, val_loader, device, use_amp)
        rec = {
            "epoch": epoch,
            "train_loss": run_loss / max(n_seen, 1),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "val_defect_dice": val["defect_dice"],
            "val_good_pos_ratio": val["good_pos_ratio"],
            "val_score": val["score"],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        improved = val["score"] > best_score + 1e-4
        if improved:
            best_score, best_epoch, best_val = val["score"], epoch, val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "kind": "unet_segmentation",
                    "config": arch_config,
                    "state_dict": best_state,
                    "metrics": {"best_val": best_val, "best_epoch": best_epoch, "num_parameters": n_params},
                    "training": {
                        "fine_tune": {
                            "base_checkpoint": str(base_path),
                            "epochs": epochs,
                            "lr": lr,
                            "hard_negatives": len(negatives),
                            "hard_positives": len(positives),
                            "repeat_negatives": int(repeat_negatives),
                            "repeat_positives": int(repeat_positives),
                            "train_images": len(train_items),
                        },
                        "trained_at": now_iso(),
                    },
                    "split_signature": base.get("split_signature", {}),
                },
                out,
            )
        if verbose and (epoch == 1 or epoch == epochs or improved):
            flag = " *" if improved else ""
            print(
                f"[unet-ft] epoch {epoch:3d}/{epochs} loss={rec['train_loss']:.4f} "
                f"val_dice={val['defect_dice']:.4f} val_good_fp={val['good_pos_ratio']:.5f} "
                f"score={val['score']:.4f} ({rec['seconds']:.0f}s){flag}"
            )
        save_json(
            finetuned_history_path(cfg),
            {"base_checkpoint": str(base_path), "best_epoch": best_epoch, "best_val": best_val, "history": history},
        )
    if best_state is None:
        raise RuntimeError("Fine-tuning produced no checkpoint.")
    model.load_state_dict(best_state)
    payload = torch.load(out, map_location="cpu", weights_only=False)
    payload["training"]["epochs_run"] = len(history)
    payload["training"]["train_seconds"] = round(time.perf_counter() - t0, 1)
    torch.save(payload, out)
    save_json(
        finetuned_history_path(cfg),
        {"base_checkpoint": str(base_path), "best_epoch": best_epoch, "best_val": best_val, "history": history},
    )
    print(
        f"[unet-ft] best epoch {best_epoch} | val_dice={best_val['defect_dice']:.4f} | "
        f"val_good_fp={best_val['good_pos_ratio']:.5f} | saved -> {out}"
    )
    return {"path": str(out), "best_epoch": best_epoch, "best_val": best_val, "history": history}


@torch.no_grad()
def full_image_validation(
    cfg: dict,
    device: torch.device,
    checkpoint_path: str,
    cats: list[str] | None = None,
    n_good_per_cat: int = 15,
    threshold: float | None = None,
    verbose: bool = False,
) -> dict:
    """Tiled full-image validation (defect Dice + good-image false positives) for checkpoint selection.

    Crop-level validation is cheap but blind to false positives outside the centre crop; this evaluates the
    actual inference path (sliding-window tiling, area filtering) on held-out validation images.
    """
    from ..models.segmentation import SegmentationPredictor

    split = load_splits(cfg)
    root = data_root(cfg)
    cats = list(cats or cfg_categories(cfg))
    seg = SegmentationPredictor(checkpoint_path, device=device)
    thr = float(seg.threshold if threshold is None else threshold)
    rng = np.random.default_rng(int(cfg["seed"]))
    per_cat: dict[str, dict] = {}
    for cat in cats:
        c = split["categories"][cat]
        tp = fp = fn = detected = 0
        for item in c["val"]:
            img = load_rgb_np(root / item["image"])
            gt = load_mask_np(root / item["mask"])
            _, mask = seg.predict(img, threshold=thr)
            tp += int((mask & gt.astype(bool)).sum())
            fp += int((mask & ~gt.astype(bool)).sum())
            fn += int((~mask & gt.astype(bool)).sum())
            detected += int(mask.any())
        n_def = len(c["val"])
        dice = 2.0 * tp / max(2 * tp + fp + fn, 1)
        idx = rng.choice(len(c["good_val"]), size=min(n_good_per_cat, len(c["good_val"])), replace=False)
        good_fp = good_pix = good_area = 0
        for i in sorted(int(v) for v in idx):
            item = c["good_val"][i]
            img = load_rgb_np(root / item["image"])
            _, mask = seg.predict(img, threshold=thr)
            good_fp += int(mask.any())
            good_pix += int(mask.sum())
            good_area += int(mask.size)
        n_good = len(idx)
        per_cat[cat] = {
            "micro_dice": float(dice),
            "defect_detection_rate": float(detected / n_def) if n_def else None,
            "good_fp_rate": float(good_fp / n_good) if n_good else None,
            "good_pixel_ratio": float(good_pix / max(1, good_area)),
            "n_defect": n_def,
            "n_good": n_good,
        }
        if verbose:
            print(
                f"[val-tiled] {cat:10s} dice={dice:.4f} det={detected}/{n_def} "
                f"good_fp={good_fp}/{n_good} good_pix={per_cat[cat]['good_pixel_ratio'] * 100:.3f}%"
            )
    macro_dice = float(np.mean([v["micro_dice"] for v in per_cat.values()]))
    macro_fp = float(np.mean([v["good_fp_rate"] or 0.0 for v in per_cat.values()]))
    macro_pix = float(np.mean([v["good_pixel_ratio"] for v in per_cat.values()]))
    return {
        "checkpoint": str(checkpoint_path),
        "threshold": thr,
        "per_category": per_cat,
        "macro_dice": macro_dice,
        "macro_good_fp_rate": macro_fp,
        "macro_good_pixel_ratio": macro_pix,
        "score": macro_dice - 0.5 * macro_fp,
    }
