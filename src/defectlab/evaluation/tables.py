"""Markdown tables rendered from the benchmark report (used in README / results)."""
from __future__ import annotations

from pathlib import Path

UNSUP_LABELS = {"patchcore": "PatchCore", "unet_autoencoder": "U-Net autoencoder", "fusion": "Fusion"}


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def pct(value, digits: int = 1) -> str:
    if value is None:
        return "-"
    try:
        return f"{100.0 * float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render_markdown(report: dict) -> str:
    cats = report["dataset"]["categories"]
    unsup = report["unsupervised"]
    macro = unsup["macro"]
    per = unsup["per_category"]
    seg = report["supervised"]["segmentation"]
    det = report["supervised"]["detection"]
    out: list[str] = []

    out.append("### Unsupervised anomaly detection — macro average over categories (official protocol)\n")
    rows = []
    for name in ("patchcore", "unet_autoencoder", "fusion"):
        m = macro[name]
        rows.append(
            [
                UNSUP_LABELS[name],
                fmt(m["image_auroc"]),
                fmt(m["image_f1"]),
                fmt(m["image_precision"]),
                fmt(m["image_recall"]),
                fmt(m["image_specificity"]),
                fmt(m["pixel_auroc"]),
                fmt(m["aupro"]),
                fmt(m["pixel_best_f1"]),
                fmt(m["pixel_best_iou"]),
            ]
        )
    out.append(
        _table(
            ["Model", "Image AUROC", "Image F1*", "Precision*", "Recall*", "Specificity*", "Pixel AUROC", "AUPRO", "Pixel F1**", "Pixel IoU**"],
            rows,
        )
    )
    out.append("\n\\* at the calibrated threshold (99th percentile of held-out normal training scores); \\** best threshold on the test set (optimistic, for reference).\n")

    for metric, title, digits in (
        ("image_auroc", "Image-level AUROC per category", 3),
        ("pixel_auroc", "Pixel-level AUROC per category (sampled pixels)", 3),
        ("aupro", "AUPRO per category (FPR ≤ 0.3)", 3),
        ("image_f1", "Image F1 at calibrated threshold per category", 3),
    ):
        out.append(f"\n### {title}\n")
        rows = []
        for c in cats:
            rows.append([c] + [fmt(per[c][n].get(metric), digits) for n in ("patchcore", "unet_autoencoder", "fusion")])
        rows.append(["**Macro**"] + [f"**{fmt(macro[n].get(metric), digits)}**" for n in ("patchcore", "unet_autoencoder", "fusion")])
        out.append(_table(["Category", "PatchCore", "U-Net AE", "Fusion"], rows))

    out.append("\n### Supervised U-Net segmentation — held-out supervised split\n")
    rows = []
    order = cats + ["overall"]
    for c in order:
        r = seg["per_category"][c] if c != "overall" else seg["overall"]
        rows.append(
            [
                "**Overall (macro)**" if c == "overall" else c,
                fmt(r["micro_dice"]),
                fmt(r["micro_iou"]),
                fmt(r["micro_precision"]),
                fmt(r["micro_recall"]),
                fmt(r["mean_image_dice"]),
                pct(r["defect_detection_rate"], 0),
                pct(r["good_false_positive_rate"], 1),
                fmt(r["pixel_auroc"]),
            ]
        )
    out.append(
        _table(
            ["Category", "Micro Dice", "Micro IoU", "Pixel precision", "Pixel recall", "Mean image Dice", "Defect detection rate", "Good FP rate", "Pixel AUROC"],
            rows,
        )
    )

    out.append("\n### Supervised YOLO11 detection & defect-type classification — held-out supervised split\n")
    rows = []
    for c in order:
        r = det["per_category"][c] if c != "overall" else det["overall"]
        rows.append(
            [
                "**Overall**" if c == "overall" else c,
                fmt(r["precision"]),
                fmt(r["recall"]),
                fmt(r["f1"]),
                fmt(r["mAP50"]),
                fmt(r["mAP50_95"]),
                pct(r["defect_detection_rate"], 0),
                pct(r["defect_type_accuracy"], 0),
                pct(r["good_false_positive_rate"], 1),
            ]
        )
    out.append(
        _table(
            ["Category", "Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95", "Defect detection rate", "Defect-type accuracy", "Good FP rate"],
            rows,
        )
    )
    out.append("\n*Good FP rate = share of defect-free test images flagged as defective by the supervised model. Supervised numbers use a 60/20/20 split of the labelled defect images and are not directly comparable to the official unsupervised protocol.*\n")
    return "\n".join(out).strip() + "\n"


def write_tables(report: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(report), encoding="utf-8")
    return p
