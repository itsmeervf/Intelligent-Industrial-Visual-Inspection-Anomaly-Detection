"""Result figures (dark theme, saved as PNG under results/figures)."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import artifacts_dir, categories as cfg_categories
from ..data.dataset import load_mask_np, load_rgb_np
from ..data.index import list_test
from ..utils import ensure_dir, load_json
from ..viz import AMBER, CYAN, draw_detections, heatmap_overlay, mask_overlay

BG = "#0b1220"
PANEL = "#111a2e"
FG = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "#334155"
COLORS = {"patchcore": "#f59e0b", "unet_autoencoder": "#a78bfa", "fusion": "#34d399", "unet": "#22d3ee", "yolo": "#fbbf24", "accuracy": "#a78bfa"}
GREEN = (52, 211, 153)


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "text.color": FG,
            "axes.labelcolor": FG,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.titlecolor": FG,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "font.size": 10,
            "legend.frameon": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.alpha": 0.35,
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def plot_unsupervised_bars(report: dict, path: Path) -> None:
    _style()
    cats = report["dataset"]["categories"]
    per = report["unsupervised"]["per_category"]
    macro = report["unsupervised"]["macro"]
    panels = [("image_auroc", "Image AUROC", 0.75), ("pixel_auroc", "Pixel AUROC", 0.70), ("aupro", "AUPRO (FPR ≤ 0.3)", 0.60)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    x = np.arange(len(cats))
    width = 0.26
    names = [("patchcore", "PatchCore"), ("unet_autoencoder", "U-Net AE"), ("fusion", "Fusion")]
    for ax, (metric, title, ymin) in zip(axes, panels):
        for i, (key, label) in enumerate(names):
            vals = [per[c][key].get(metric) or 0.0 for c in cats]
            ax.bar(x + (i - 1) * width, vals, width, color=COLORS[key], label=f"{label} (macro {macro[key].get(metric, 0):.3f})", edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=20, ha="right")
        ax.set_ylim(ymin, 1.005)
        ax.set_title(title)
        ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Unsupervised anomaly detection on MVTec AD (official protocol)", fontsize=14, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def plot_score_distributions(report: dict, path: Path) -> None:
    _style()
    cats = report["dataset"]["categories"]
    per = report["unsupervised"]["per_category"]
    ncols = 3
    nrows = int(np.ceil(len(cats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, cat in zip(axes, cats):
        fus = per[cat]["fusion"]
        good = np.asarray(fus.get("scores_good", []), dtype=np.float32)
        defect = np.asarray(fus.get("scores_defect", []), dtype=np.float32)
        thr = float(fus.get("threshold", 0.0))
        lo = float(min(good.min(initial=0), defect.min(initial=0), thr)) - 0.5
        hi = float(max(good.max(initial=1), defect.max(initial=1), thr)) + 0.5
        bins = np.linspace(lo, hi, 34)
        ax.hist(good, bins=bins, color=COLORS["fusion"], alpha=0.65, label=f"good (n={len(good)})")
        ax.hist(defect, bins=bins, color="#f87171", alpha=0.65, label=f"defect (n={len(defect)})")
        ax.axvline(thr, color="#f8fafc", linestyle="--", linewidth=1.4, label=f"threshold z={thr:.2f}")
        ax.set_yscale("log")
        ax.set_title(cat)
        ax.set_xlabel("fused anomaly z-score")
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes[len(cats):]:
        ax.axis("off")
    fig.suptitle("Fused anomaly score distributions: normal vs defective test images", fontsize=14, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def plot_supervised_bars(report: dict, path: Path) -> None:
    _style()
    cats = report["dataset"]["categories"]
    seg = report["supervised"]["segmentation"]
    det = report["supervised"]["detection"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    x = np.arange(len(cats))
    # U-Net segmentation
    ax = axes[0]
    vals = [seg["per_category"][c]["micro_dice"] or 0.0 for c in cats]
    ax.bar(x, vals, 0.55, color=COLORS["unet"], edgecolor="none")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=FG)
    ax.axhline(seg["overall"]["micro_dice"] or 0.0, color="#f8fafc", linestyle="--", linewidth=1.2, label=f"macro Dice {seg['overall']['micro_dice']:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("micro Dice (pixel level)")
    ax.set_title("U-Net defect segmentation")
    ax.legend(fontsize=8.5, loc="upper right")
    # YOLO
    ax = axes[1]
    w = 0.26
    series = [("mAP50", "mAP@0.5", COLORS["yolo"]), ("f1", "Detection F1", COLORS["unet"]), ("defect_type_accuracy", "Defect-type accuracy", COLORS["accuracy"])]
    for i, (key, label, color) in enumerate(series):
        vals = [det["per_category"][c].get(key) or 0.0 for c in cats]
        ax.bar(x + (i - 1) * w, vals, w, color=color, label=f"{label} ({det['overall'].get(key) or 0:.3f})", edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("YOLO11 defect detection & classification")
    ax.legend(fontsize=8.5, loc="upper right", ncol=1)
    fig.suptitle("Supervised models on the held-out supervised split (60/20/20 of labelled defects)", fontsize=14, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, path)


def plot_training_curves(cfg: dict, path: Path) -> bool:
    logs = artifacts_dir(cfg) / "logs"
    cats = cfg_categories(cfg)
    ae_hist = {}
    for cat in cats:
        d = load_json(logs / f"ae_{cat}.json") or {}
        if d.get("history"):
            ae_hist[cat] = d["history"]
    unet_hist = (load_json(logs / "unet_history.json") or {}).get("history", [])
    ft_hist = (load_json(logs / "unet_ft_history.json") or {}).get("history", [])
    if not (load_json(logs / "unet_selection.json") or {}).get("promoted"):
        ft_hist = []
    if not ae_hist and not unet_hist:
        return False
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    cmap = plt.get_cmap("tab10")
    ax = axes[0]
    for i, (cat, hist) in enumerate(ae_hist.items()):
        ax.plot([h["epoch"] for h in hist], [h["loss"] for h in hist], color=cmap(i % 10), label=cat, linewidth=1.8)
    ax.set_title("U-Net autoencoder — training loss (normal images only)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("L1 + SSIM loss")
    ax.legend(fontsize=8, ncol=2)
    ax = axes[1]
    if unet_hist:
        ep = [h["epoch"] for h in unet_hist]
        ax.plot(ep, [h["train_loss"] for h in unet_hist], color=COLORS["unet"], label="train loss", linewidth=1.8)
        ax.set_xlabel("epoch")
        ax.set_ylabel("BCE + Dice loss", color=COLORS["unet"])
        ax2 = ax.twinx()
        ax2.plot(ep, [h["val_defect_dice"] for h in unet_hist], color="#fbbf24", label="val defect Dice", linewidth=1.8)
        ax2.set_ylabel("val defect Dice", color="#fbbf24")
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(GRID)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8.5, loc="center right")
        best_ep = max(unet_hist, key=lambda h: h["val_score"])["epoch"]
        ax.axvline(best_ep, color="#f8fafc", linestyle=":", linewidth=1.1)
        if ft_hist:
            # second stage: hard-example fine-tuning continues the epoch axis (base epochs 1..N)
            offset = len(unet_hist)
            ep_ft = [offset + h["epoch"] for h in ft_hist]
            ax.plot(ep_ft, [h["train_loss"] for h in ft_hist], color=COLORS["unet"], linestyle="--",
                    linewidth=1.5, label="_nolegend_")
            ax2.plot(ep_ft, [h["val_defect_dice"] for h in ft_hist], color="#fbbf24", linestyle="--",
                     linewidth=1.5, label="_nolegend_")
            ax.axvline(offset + 0.5, color=GRID, linestyle="-", linewidth=1.2)
            ax.text(offset + 1.0, ax.get_ylim()[1] * 0.97, "hard-example fine-tune", color=MUTED, fontsize=8, va="top")
            ft_best = max(ft_hist, key=lambda h: h["val_score"])["epoch"]
            ax.set_title(f"Supervised U-Net — base best epoch {best_ep}, fine-tuned best epoch {ft_best}")
        else:
            ax.set_title(f"Supervised U-Net — best epoch {best_ep}")
    fig.suptitle("Training dynamics", fontsize=14, fontweight="bold", color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, path)
    return True


def plot_qualitative_grid(cfg: dict, device, path: Path) -> bool:
    from ..pipeline import InferencePipeline, display_heat_from_norm

    pipe = InferencePipeline(cfg, device=device)
    if pipe.seg is None or pipe.yolo is None or not pipe.patchcore or not pipe.autoencoder:
        return False
    _style()
    cats = cfg_categories(cfg)
    w = pipe.fusion_w
    columns = ["Input (MVTec AD test defect)", "Ground-truth mask", "Fused anomaly map", "U-Net segmentation", "YOLO detections"]
    fig, axes = plt.subplots(len(cats), len(columns), figsize=(15.5, 3.15 * len(cats)))
    axes = np.atleast_2d(axes)
    for r, cat in enumerate(cats):
        items = [it for it in list_test(cfg, cat) if not it["is_good"] and it["mask"] is not None]
        defects = sorted({it["defect"] for it in items})
        target = defects[len(defects) // 2]
        cand = [it for it in items if it["defect"] == target]
        item = cand[len(cand) // 2]
        img_full = load_rgb_np(item["image"])
        gt_full = load_mask_np(item["mask"])
        pc, ae, seg, yolo = pipe.patchcore[cat], pipe.autoencoder[cat], pipe.seg, pipe.yolo
        pc_score, pc_map = pc.predict(img_full)
        ae_score, ae_map = ae.predict(img_full)
        z = w * pc.zscore(pc_score) + (1.0 - w) * ae.zscore(ae_score)
        thr = w * pc.threshold_z() + (1.0 - w) * ae.threshold_z()
        norm = w * pc_map / float(pc.calibration.get("map_norm", 1.0)) + (1.0 - w) * ae_map / float(ae.calibration.get("map_norm", 1.0))
        heat = display_heat_from_norm(norm)
        _, seg_mask = seg.predict(img_full)
        dets = yolo.predict(img_full, conf=pipe.det_conf)
        panels = [
            (img_full, f"{item['defect']} (z={z:.1f} vs thr {thr:.1f})"),
            (mask_overlay(img_full, gt_full, color=GREEN, alpha=0.45), f"GT: {item['defect']}"),
            (heatmap_overlay(img_full, heat, alpha=0.5), "anomaly score map"),
            (mask_overlay(img_full, seg_mask, color=CYAN, alpha=0.40), "predicted mask" if seg_mask.any() else "no mask predicted"),
            (draw_detections(img_full, dets, color=AMBER), f"{dets[0]['defect_type']} {dets[0]['confidence']:.2f}" if dets else "no detection"),
        ]
        for c, (panel, caption) in enumerate(panels):
            ax = axes[r, c]
            disp = cv2.resize(panel, (360, 360), interpolation=cv2.INTER_AREA)
            ax.imshow(disp)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(columns[c], fontsize=11, pad=10)
            ax.set_xlabel(caption, fontsize=8.5, color=FG if c in (0, 4) else MUTED, labelpad=6)
            if c == 0:
                ax.set_ylabel(cat, fontsize=11, fontweight="bold", color=FG, labelpad=8)
    fig.suptitle("Qualitative results on held-out test defects (official protocol, one sample per category)", fontsize=14, fontweight="bold", color=FG, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.6, w_pad=0.6)
    _save(fig, path)
    return True


def make_all_figures(cfg: dict, report: dict, device, fig_dir: str | Path) -> list[str]:
    fig_dir = ensure_dir(fig_dir)
    made: list[str] = []
    plot_unsupervised_bars(report, fig_dir / "auroc_comparison.png")
    made.append("auroc_comparison.png")
    plot_score_distributions(report, fig_dir / "anomaly_distributions.png")
    made.append("anomaly_distributions.png")
    plot_supervised_bars(report, fig_dir / "supervised_scores.png")
    made.append("supervised_scores.png")
    if plot_training_curves(cfg, fig_dir / "training_curves.png"):
        made.append("training_curves.png")
    if plot_qualitative_grid(cfg, device, fig_dir / "qualitative_grid.png"):
        made.append("qualitative_grid.png")
    print(f"[eval] figures -> {', '.join(made)}")
    return made
