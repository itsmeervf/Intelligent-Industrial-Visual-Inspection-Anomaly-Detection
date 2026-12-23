"""Inject the generated benchmark tables and figures into README.md (between the RESULTS markers).

Usage:  .venv\\Scripts\\python.exe scripts\\update_readme_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defectlab.evaluation.tables import render_markdown  # noqa: E402

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _f(v, d: int = 3) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def _pct(v, d: int = 1) -> str:
    if v is None:
        return "-"
    return f"{100.0 * float(v):.{d}f}%"


def observations(report: dict) -> list[str]:
    cats = report["dataset"]["categories"]
    unsup = report["unsupervised"]
    macro, per = unsup["macro"], unsup["per_category"]
    seg = report["supervised"]["segmentation"]
    det = report["supervised"]["detection"]["overall"]
    out: list[str] = []

    # ---- unsupervised ---------------------------------------------------- #
    ranked_img = sorted(macro, key=lambda k: (macro[k].get("image_auroc") or 0.0), reverse=True)
    labels = {"patchcore": "PatchCore", "unet_autoencoder": "U-Net AE", "fusion": "Fusion"}
    parts = ", ".join(f"{labels[k]} {_f(macro[k].get('image_auroc'))}" for k in ("patchcore", "unet_autoencoder", "fusion"))
    out.append(f"**Anomaly detection (image AUROC, macro over {len(cats)} categories):** {parts} — best: `{labels[ranked_img[0]]}`.")
    ranked_pix = sorted(macro, key=lambda k: (macro[k].get("pixel_auroc") or 0.0), reverse=True)
    parts = ", ".join(
        f"{labels[k]} {_f(macro[k].get('pixel_auroc'))} (AUROC) / {_f(macro[k].get('aupro'))} (AUPRO)"
        for k in ("patchcore", "unet_autoencoder", "fusion")
    )
    out.append(f"**Localisation (macro):** {parts} — best pixel AUROC: `{labels[ranked_pix[0]]}`.")
    parts = ", ".join(
        f"{labels[k]} F1 {_f(macro[k].get('image_f1'))}, recall {_f(macro[k].get('image_recall'))}, specificity {_f(macro[k].get('image_specificity'))}"
        for k in ("patchcore", "unet_autoencoder", "fusion")
    )
    out.append(f"**Detection at the calibrated threshold (macro):** {parts}.")
    best_cat = max(cats, key=lambda c: (per[c]["fusion"].get("image_auroc") or 0.0))
    worst_cat = min(cats, key=lambda c: (per[c]["fusion"].get("image_auroc") or 0.0))
    best_pix = max(cats, key=lambda c: (per[c]["fusion"].get("pixel_auroc") or 0.0))
    worst_pix = min(cats, key=lambda c: (per[c]["fusion"].get("pixel_auroc") or 0.0))
    out.append(
        f"**Hardest / easiest categories for the fused anomaly score:** image AUROC best on `{best_cat}` "
        f"({_f(per[best_cat]['fusion'].get('image_auroc'))}), weakest on `{worst_cat}` "
        f"({_f(per[worst_cat]['fusion'].get('image_auroc'))}); pixel AUROC best on `{best_pix}` "
        f"({_f(per[best_pix]['fusion'].get('pixel_auroc'))}), weakest on `{worst_pix}` "
        f"({_f(per[worst_pix]['fusion'].get('pixel_auroc'))}, AUPRO {_f(per[worst_pix]['fusion'].get('aupro'))})."
    )

    # ---- supervised segmentation ---------------------------------------- #
    so = seg["overall"]
    best_d = max(cats, key=lambda c: seg["per_category"][c].get("micro_dice") or 0.0)
    worst_d = min(cats, key=lambda c: seg["per_category"][c].get("micro_dice") or 0.0)
    out.append(
        f"**Supervised U-Net segmentation:** micro Dice {_f(so.get('micro_dice'))}, micro IoU {_f(so.get('micro_iou'))} "
        f"(macro over categories); defect detection rate {_pct(so.get('defect_detection_rate'), 0)}, "
        f"good-image false-positive rate {_pct(so.get('good_false_positive_rate'), 1)}, pixel AUROC {_f(so.get('pixel_auroc'))}. "
        f"Best Dice on `{best_d}` ({_f(seg['per_category'][best_d].get('micro_dice'))}), lowest on `{worst_d}` "
        f"({_f(seg['per_category'][worst_d].get('micro_dice'))})."
    )

    # ---- supervised detection / classification --------------------------- #
    out.append(
        f"**Supervised YOLO11 detection (pooled):** precision {_f(det.get('precision'))}, recall {_f(det.get('recall'))}, "
        f"F1 {_f(det.get('f1'))}, mAP@0.5 {_f(det.get('mAP50'))}, mAP@0.5:0.95 {_f(det.get('mAP50_95'))}; "
        f"defect detection rate {_pct(det.get('defect_detection_rate'), 0)}, defect-type accuracy "
        f"{_pct(det.get('defect_type_accuracy'), 0)} (top-1 box correct), good-image false-positive rate "
        f"{_pct(det.get('good_false_positive_rate'), 1)}."
    )
    yper = report["supervised"]["detection"]["per_category"]
    best_y = max(cats, key=lambda c: yper[c].get("defect_type_accuracy") or 0.0)
    worst_y = min(cats, key=lambda c: yper[c].get("defect_type_accuracy") or 0.0)
    out.append(
        f"**Defect-type classification spread:** highest top-1 type accuracy on `{best_y}` "
        f"({_pct(yper[best_y].get('defect_type_accuracy'), 0)}), lowest on `{worst_y}` "
        f"({_pct(yper[worst_y].get('defect_type_accuracy'), 0)}; mAP@0.5 {_f(yper[worst_y].get('mAP50'))})."
    )
    out.append(
        "_Reading note:_ the unsupervised protocol trains only on normal images, so its AUROC / AUPRO are "
        "directly comparable to the MVTec AD literature (for these six categories); the supervised rows use "
        "labelled defects and a non-standard split and are reported separately on purpose."
    )
    return out


def main() -> None:
    res = ROOT / "results"
    report = json.loads((res / "metrics.json").read_text(encoding="utf-8"))
    tables = (res / "tables.md").read_text(encoding="utf-8") if (res / "tables.md").exists() else render_markdown(report)
    figs = []
    for name, caption in (
        ("auroc_comparison.png", "Unsupervised anomaly detection per category: image AUROC, pixel AUROC and AUPRO."),
        ("anomaly_distributions.png", "Fused anomaly z-score distributions of normal vs defective test images per category (dashed line = calibrated threshold)."),
        ("supervised_scores.png", "Supervised U-Net segmentation Dice and YOLO11 mAP@0.5 / F1 / defect-type accuracy."),
        ("training_curves.png", "Training dynamics: autoencoder reconstruction loss and supervised U-Net validation Dice."),
        ("qualitative_grid.png", "Qualitative examples on held-out test defects: input, ground truth, fused anomaly map, U-Net mask, YOLO boxes."),
    ):
        if (res / "figures" / name).exists():
            figs.append(f"![{caption}](results/figures/{name})\n\n_{caption}_\n")

    lines: list[str] = []
    lines.append(
        f"_Generated by `.venv\\Scripts\\python.exe -m defectlab evaluate` on {report.get('generated_at', '')} "
        f"(device: {report.get('devices', '')}). Raw numbers: `results/metrics.json`, `results/metrics.csv`; "
        f"tables: `results/tables.md`; figures: `results/figures/`._\n"
    )
    lines.append(tables.rstrip() + "\n")
    lines.append("### Key observations\n")
    lines += [f"* {o}" for o in observations(report)]
    if figs:
        lines.append("\n### Figures\n")
        lines += figs
    body = "\n".join(lines).strip() + "\n"

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    a, b = text.index(START) + len(START), text.index(END)
    readme.write_text(text[:a] + "\n" + body + text[b:], encoding="utf-8")
    print(f"[readme] results injected ({len(body)} chars, {len(figs)} figures)")


if __name__ == "__main__":
    main()
