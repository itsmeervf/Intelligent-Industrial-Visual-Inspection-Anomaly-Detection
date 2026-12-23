"""Benchmark every model on the selected MVTec AD categories and write results/.

Two protocols are reported separately (see ``data/index.py``):
  * unsupervised / official: train on train/good only, test on all of test/;
  * supervised: defects from test/ split 60/20/20 (train/val/test), good
    negatives from train/good (train/val) and test/good (test).
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from ..config import artifacts_dir, categories as cfg_categories, data_root, results_dir
from ..data.dataset import load_mask_np, load_rgb_np
from ..data.index import class_names, list_test, load_splits
from ..imaging import mask_to_boxes
from ..metrics import (
    AuproAccumulator,
    PixelMetricAccumulator,
    best_f1_threshold,
    classification_report_from_detections,
    counts_to_scores,
    detection_report,
    image_auroc,
    mask_counts,
    threshold_metrics,
)
from ..models.autoencoder import AutoencoderDetector
from ..models.patchcore import PatchCoreDetector
from ..models.segmentation import SegmentationPredictor
from ..models.yolo import YoloPredictor
from ..training.autoencoder import autoencoder_checkpoint_path
from ..training.patchcore import patchcore_checkpoint_path
from ..training.segmentation import seg_checkpoint_path
from ..training.yolo import yolo_best_path
from ..utils import device_label, ensure_dir, get_device, load_json, now_iso, save_json

UNSUP_MODELS = ("patchcore", "unet_autoencoder", "fusion")
UNSUP_MACRO_KEYS = (
    "image_auroc",
    "image_f1",
    "image_precision",
    "image_recall",
    "image_specificity",
    "image_balanced_accuracy",
    "best_f1",
    "pixel_auroc",
    "aupro",
    "pixel_best_f1",
    "pixel_best_iou",
)
SEG_MACRO_KEYS = (
    "micro_dice",
    "micro_iou",
    "micro_precision",
    "micro_recall",
    "mean_image_dice",
    "mean_image_iou",
    "defect_detection_rate",
    "good_false_positive_rate",
    "pixel_auroc",
    "image_auroc",
)
DET_MACRO_KEYS = (
    "precision",
    "recall",
    "f1",
    "mAP50",
    "mAP50_95",
    "defect_detection_rate",
    "defect_type_accuracy",
    "defect_type_accuracy_given_detected",
    "good_false_positive_rate",
)


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return float(np.mean(vals)) if vals else None


def macro_average(per_category: dict, keys) -> dict:
    out: dict = {}
    for key in keys:
        out[key] = _mean([per_category[c].get(key) for c in per_category])
    return out


# --------------------------------------------------------------------------- #
# Unsupervised protocol (official MVTec AD protocol)
# --------------------------------------------------------------------------- #

def evaluate_unsupervised_category(cfg: dict, cat: str, pc: PatchCoreDetector, ae: AutoencoderDetector, seed: int = 0) -> dict:
    items = list_test(cfg, cat)
    w = float(cfg["anomaly"]["fusion"]["patchcore_weight"])
    acc = {
        name: {"labels": [], "scores": [], "good": [], "defect": [], "pix": PixelMetricAccumulator(seed=seed), "pro": AuproAccumulator(seed=seed)}
        for name in UNSUP_MODELS
    }
    for item in items:
        img = load_rgb_np(item["image"])
        label = 0 if item["is_good"] else 1
        gt = load_mask_np(item["mask"]) if item["mask"] is not None else None
        pc_score, pc_map = pc.predict(img)
        ae_score, ae_map = ae.predict(img)
        z_pc, z_ae = pc.zscore(pc_score), ae.zscore(ae_score)
        norm_pc = pc_map / float(pc.calibration.get("map_norm", 1.0) or 1.0)
        norm_ae = ae_map / float(ae.calibration.get("map_norm", 1.0) or 1.0)
        values = {
            "patchcore": (float(pc_score), pc_map),
            "unet_autoencoder": (float(ae_score), ae_map),
            "fusion": (float(w * z_pc + (1.0 - w) * z_ae), w * norm_pc + (1.0 - w) * norm_ae),
        }
        for name, (score, amap) in values.items():
            a = acc[name]
            a["labels"].append(label)
            a["scores"].append(float(score))
            (a["defect"] if label else a["good"]).append(float(score))
            if gt is not None:
                a["pix"].update(amap, gt)
                a["pro"].update(amap, gt)

    thresholds = {
        "patchcore": float(pc.calibration.get("threshold", 0.0)),
        "unet_autoencoder": float(ae.calibration.get("threshold", 0.0)),
        "fusion": float(w * pc.threshold_z() + (1.0 - w) * ae.threshold_z()),
    }
    out: dict = {}
    for name in UNSUP_MODELS:
        a = acc[name]
        labels, scores = a["labels"], a["scores"]
        tm = threshold_metrics(labels, scores, thresholds[name])
        bf = best_f1_threshold(labels, scores)
        pix = a["pix"].compute()
        aupro = a["pro"].compute()
        out[name] = {
            "n_test": len(labels),
            "n_good": len(a["good"]),
            "n_defect": len(a["defect"]),
            "image_auroc": image_auroc(labels, scores),
            "threshold": thresholds[name],
            "image_f1": tm["f1"],
            "image_precision": tm["precision"],
            "image_recall": tm["recall"],
            "image_specificity": tm["specificity"],
            "image_accuracy": tm["accuracy"],
            "image_balanced_accuracy": tm["balanced_accuracy"],
            "tp": tm["tp"],
            "fp": tm["fp"],
            "tn": tm["tn"],
            "fn": tm["fn"],
            "best_f1": bf["f1"],
            "best_f1_threshold": bf["threshold"],
            "best_f1_precision": bf["precision"],
            "best_f1_recall": bf["recall"],
            "pixel_auroc": pix["pixel_auroc"],
            "aupro": aupro,
            "pixel_best_f1": pix["pixel_best_f1"],
            "pixel_best_iou": pix["pixel_best_iou"],
            "pixel_best_dice": pix["pixel_best_dice"],
            "mean_score_good": float(np.mean(a["good"])) if a["good"] else None,
            "mean_score_defect": float(np.mean(a["defect"])) if a["defect"] else None,
        }
    out["patchcore"].update({"threshold_raw": thresholds["patchcore"], "threshold_z": pc.threshold_z()})
    out["unet_autoencoder"].update({"threshold_raw": thresholds["unet_autoencoder"], "threshold_z": ae.threshold_z()})
    out["fusion"].update(
        {
            "threshold_z": thresholds["fusion"],
            "weights": {"patchcore": w, "unet_autoencoder": 1.0 - w},
            "scores_good": acc["fusion"]["good"],
            "scores_defect": acc["fusion"]["defect"],
        }
    )
    return out


# --------------------------------------------------------------------------- #
# Supervised segmentation (held-out supervised split)
# --------------------------------------------------------------------------- #

def evaluate_segmentation_category(cfg: dict, cat: str, seg: SegmentationPredictor, split: dict, seed: int = 0) -> dict:
    root = data_root(cfg)
    c = split["categories"][cat]
    pix = PixelMetricAccumulator(seed=seed)
    micro_tp = micro_fp = micro_fn = 0
    dices, ious = [], []
    labels: list[int] = []
    scores: list[float] = []
    detected = 0
    for item in c["test"]:
        img = load_rgb_np(root / item["image"])
        gt = load_mask_np(root / item["mask"])
        prob, mask = seg.predict(img, threshold=seg.threshold)
        tp, fp, fn = mask_counts(mask, gt)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        sc = counts_to_scores(tp, fp, fn)
        dices.append(sc["dice"])
        ious.append(sc["iou"])
        detected += int(mask.any())
        labels.append(1)
        scores.append(float(np.max(prob)))
        pix.update(prob, gt)
    good_fp = 0
    for item in c["good_test"]:
        img = load_rgb_np(root / item["image"])
        prob, mask = seg.predict(img, threshold=seg.threshold)
        good_fp += int(mask.any())
        labels.append(0)
        scores.append(float(np.max(prob)))
    micro = counts_to_scores(micro_tp, micro_fp, micro_fn)
    pixc = pix.compute()
    n_def, n_good = len(c["test"]), len(c["good_test"])
    return {
        "n_test_defect": n_def,
        "n_test_good": n_good,
        "threshold": float(seg.threshold),
        "micro_dice": micro["dice"],
        "micro_iou": micro["iou"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "mean_image_dice": float(np.mean(dices)) if dices else None,
        "mean_image_iou": float(np.mean(ious)) if ious else None,
        "defect_detection_rate": float(detected / n_def) if n_def else None,
        "good_false_positive_rate": float(good_fp / n_good) if n_good else None,
        "pixel_auroc": pixc["pixel_auroc"],
        "image_auroc": image_auroc(labels, scores),
        "pixel_tp": int(micro_tp),
        "pixel_fp": int(micro_fp),
        "pixel_fn": int(micro_fn),
    }


# --------------------------------------------------------------------------- #
# Supervised detection / classification (YOLO)
# --------------------------------------------------------------------------- #

def _yolo_records(cfg: dict, split: dict, cats: list[str]) -> list[dict]:
    root = data_root(cfg)
    names = class_names(cfg)
    idx = {n: i for i, n in enumerate(names)}
    min_area = int(cfg["detection"]["min_component_area"])
    records: list[dict] = []
    for cat in cats:
        c = split["categories"][cat]
        for part, is_good in (("test", False), ("good_test", True)):
            for item in c[part]:
                img = load_rgb_np(root / item["image"])
                boxes: list[list[float]] = []
                label = -1
                if item.get("mask"):
                    boxes = mask_to_boxes(load_mask_np(root / item["mask"]), min_area=min_area, expand=2)
                    label = idx[f"{cat}__{item['defect']}"]
                records.append(
                    {
                        "category": cat,
                        "image": img,
                        "is_good": is_good,
                        "defect": item["defect"],
                        "gt_boxes": boxes,
                        "gt_labels": [label] * len(boxes),
                        "gt_label": label,
                    }
                )
    return records


def _summarize_yolo(records: list[dict], preds: list[list[dict]], idx: dict[str, int]) -> dict:
    gt_records = [{"boxes": r["gt_boxes"], "labels": r["gt_labels"]} for r in records]
    pred_records = [
        [{"bbox": p["bbox"], "label": idx[p["class_name"]], "score": p["confidence"]} for p in plist] for plist in preds
    ]
    det = detection_report(gt_records, pred_records)
    defect_rec = [(r, plist) for r, plist in zip(records, preds) if not r["is_good"]]
    good_rec = [(r, plist) for r, plist in zip(records, preds) if r["is_good"]]
    gt_defects = [r["defect"] for r, _ in defect_rec]
    top1 = [(plist[0]["defect_type"] if plist else None) for _, plist in defect_rec]
    counts = [len(plist) for _, plist in defect_rec]
    cls = classification_report_from_detections(gt_defects, top1, counts)
    good_fp = sum(1 for _, plist in good_rec if len(plist) > 0)
    cls["n_good_images"] = len(good_rec)
    cls["good_false_positive_rate"] = float(good_fp / len(good_rec)) if good_rec else None
    return {"detection": det, "classification": cls}


def evaluate_yolo(cfg: dict, split: dict, yolo: YoloPredictor, cats: list[str]) -> dict:
    names = class_names(cfg)
    idx = {n: i for i, n in enumerate(names)}
    records = _yolo_records(cfg, split, cats)
    images = [r["image"] for r in records]
    preds = yolo.predict_batch(images, conf=float(cfg["detection"]["conf"]))
    overall = _summarize_yolo(records, preds, idx)
    per_category: dict = {}
    for cat in cats:
        sel = [(r, p) for r, p in zip(records, preds) if r["category"] == cat]
        per_category[cat] = _summarize_yolo([r for r, _ in sel], [p for _, p in sel], idx)
    return {"overall": overall, "per_category": per_category}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def _flatten_detection(summary: dict) -> dict:
    d, c = summary["detection"], summary["classification"]
    return {
        "precision": d.get("precision"),
        "recall": d.get("recall"),
        "f1": d.get("f1"),
        "tp": d.get("tp"),
        "fp": d.get("fp"),
        "fn": d.get("fn"),
        "mAP50": d.get("mAP50"),
        "mAP50_95": d.get("mAP50_95"),
        "n_images": d.get("n_images"),
        "defect_detection_rate": c.get("defect_detection_rate"),
        "defect_type_accuracy": c.get("defect_type_accuracy"),
        "defect_type_accuracy_given_detected": c.get("defect_type_accuracy_given_detected"),
        "good_false_positive_rate": c.get("good_false_positive_rate"),
        "n_defect_images": c.get("n_defect_images"),
        "n_good_images": c.get("n_good_images"),
    }


def _write_metrics_csv(report: dict, path: Path) -> None:
    rows: list[dict] = []

    def add(protocol: str, task: str, category: str, model: str, metrics: dict) -> None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append({"protocol": protocol, "task": task, "category": category, "model": model, "metric": key, "value": value})

    unsup = report["unsupervised"]
    for name in UNSUP_MODELS:
        add("unsupervised", "anomaly", "macro", name, unsup["macro"][name])
        for cat, res in unsup["per_category"].items():
            add("unsupervised", "anomaly", cat, name, {k: v for k, v in res[name].items() if not isinstance(v, list)})
    seg = report["supervised"]["segmentation"]
    add("supervised_split", "segmentation", "overall", "unet", seg["overall"])
    for cat, res in seg["per_category"].items():
        add("supervised_split", "segmentation", cat, "unet", res)
    det = report["supervised"]["detection"]
    add("supervised_split", "detection", "overall", "yolo", det["overall"])
    for cat, res in det["per_category"].items():
        add("supervised_split", "detection", cat, "yolo", res)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["protocol", "task", "category", "model", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def _model_metadata(cfg: dict, cats: list[str], device: torch.device, split: dict) -> dict:
    pc_logs = {c: load_json(artifacts_dir(cfg) / "logs" / f"patchcore_{c}.json", {}) for c in cats}
    ae_logs = {c: load_json(artifacts_dir(cfg) / "logs" / f"ae_{c}.json", {}) for c in cats}
    seg_ckpt = torch.load(seg_checkpoint_path(cfg), map_location="cpu", weights_only=False)
    yolo_export = load_json(artifacts_dir(cfg) / "yolo_dataset" / "export_stats.json", {})
    return {
        "patchcore": {
            "backbone": cfg["anomaly"]["patchcore"]["backbone"],
            "image_size": cfg["anomaly"]["patchcore"]["image_size"],
            "coreset_ratio": cfg["anomaly"]["patchcore"]["coreset_ratio"],
            "bank_fraction": cfg["anomaly"]["patchcore"]["bank_fraction"],
            "training": "unsupervised: normal patches only (no gradients)",
            "fit_info": {c: pc_logs[c].get("fit", {}) for c in cats},
        },
        "unet_autoencoder": {
            "architecture": "U-Net reconstruction autoencoder (GroupNorm, SiLU, depth 4)",
            "image_size": cfg["anomaly"]["autoencoder"]["image_size"],
            "epochs": cfg["anomaly"]["autoencoder"]["epochs"],
            "loss": f"L1 + {cfg['anomaly']['autoencoder']['ssim_weight']} * (1 - SSIM)",
            "training": "unsupervised: normal images only",
            "training_info": {c: {k: v for k, v in ae_logs[c].items() if k not in ("history", "calibration")} for c in cats},
        },
        "unet_segmentation": {
            "architecture": "U-Net segmentation (GroupNorm, SiLU, depth 4)",
            "training": seg_ckpt.get("training", {}),
            "config": seg_ckpt.get("config", {}),
            "best_val": seg_ckpt.get("metrics", {}),
        },
        "yolo": {
            "model": cfg["detection"]["model"],
            "imgsz": cfg["detection"]["imgsz"],
            "epochs": cfg["detection"]["epochs"],
            "export_stats": yolo_export.get("stats", {}),
            "num_classes": len(yolo_export.get("classes", [])),
        },
        "split": {c: {k: len(v) for k, v in split["categories"][c].items()} for c in cats},
    }


def run_full_evaluation(cfg: dict, device: str | torch.device | None = None, make_figures: bool = True, verbose: bool = True) -> dict:
    device = torch.device(device) if device is not None else get_device(cfg["runtime"]["device"])
    cats = cfg_categories(cfg)
    needed = [patchcore_checkpoint_path(cfg, c) for c in cats] + [autoencoder_checkpoint_path(cfg, c) for c in cats]
    needed += [seg_checkpoint_path(cfg), yolo_best_path(cfg)]
    missing = [str(p) for p in needed if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing model artifacts; train first:\n  " + "\n  ".join(missing))
    res_dir = ensure_dir(results_dir(cfg))
    ensure_dir(res_dir / "figures")
    split = load_splits(cfg)

    t0 = time.perf_counter()
    pcs = {c: PatchCoreDetector.load(patchcore_checkpoint_path(cfg, c), device=device) for c in cats}
    aes = {c: AutoencoderDetector.load(autoencoder_checkpoint_path(cfg, c), device=device) for c in cats}
    seg = SegmentationPredictor(seg_checkpoint_path(cfg), device=device)
    yolo = YoloPredictor(yolo_best_path(cfg), device=device, conf=float(cfg["detection"]["conf"]), iou=float(cfg["detection"]["iou"]), imgsz=int(cfg["detection"]["imgsz"]))
    if verbose:
        print(f"[eval] loaded models on {device_label(device)} in {time.perf_counter() - t0:.1f}s")

    unsup_per_cat: dict = {}
    for cat in cats:
        t = time.perf_counter()
        unsup_per_cat[cat] = evaluate_unsupervised_category(cfg, cat, pcs[cat], aes[cat], seed=int(cfg["seed"]))
        if verbose:
            f = unsup_per_cat[cat]["fusion"]
            print(
                f"[eval] unsupervised {cat:10s} fusion: image AUROC={f['image_auroc']:.4f} pixel AUROC={f['pixel_auroc']:.4f} "
                f"AUPRO={f['aupro']:.4f} ({time.perf_counter() - t:.0f}s)"
            )
    unsup_macro = {name: macro_average({c: unsup_per_cat[c][name] for c in cats}, UNSUP_MACRO_KEYS) for name in UNSUP_MODELS}

    seg_per_cat: dict = {}
    for cat in cats:
        seg_per_cat[cat] = evaluate_segmentation_category(cfg, cat, seg, split, seed=int(cfg["seed"]))
        if verbose:
            r = seg_per_cat[cat]
            print(f"[eval] supervised seg {cat:10s} dice={r['micro_dice']:.4f} good_fp={r['good_false_positive_rate']:.3f}")
    seg_overall = macro_average(seg_per_cat, SEG_MACRO_KEYS)
    seg_overall.update(
        {
            "pixel_tp": int(sum(r["pixel_tp"] for r in seg_per_cat.values())),
            "pixel_fp": int(sum(r["pixel_fp"] for r in seg_per_cat.values())),
            "pixel_fn": int(sum(r["pixel_fn"] for r in seg_per_cat.values())),
        }
    )

    yolo_res = evaluate_yolo(cfg, split, yolo, cats)
    det_overall = _flatten_detection(yolo_res["overall"])
    det_per_cat = {c: _flatten_detection(yolo_res["per_category"][c]) for c in cats}
    if verbose:
        print(
            f"[eval] supervised YOLO overall: P={det_overall['precision']:.3f} R={det_overall['recall']:.3f} "
            f"mAP50={det_overall['mAP50']:.3f} type_acc={det_overall['defect_type_accuracy']:.3f}"
        )

    report = {
        "generated_at": now_iso(),
        "project": cfg.get("project", "DefectLab"),
        "dataset": {
            "name": "MVTec AD",
            "categories": cats,
            "source": f"huggingface:{cfg['data']['hf_repo']}",
            "license": "CC BY-NC-SA 4.0 (research / non-commercial use only)",
            "num_classes": len(class_names(cfg)),
        },
        "devices": device_label(device),
        "protocols": {
            "unsupervised": "Official MVTec AD protocol: trained on train/good only (no defect labels), tested on every image of test/ (good + defective) with ground-truth masks. Threshold = 99th percentile of scores on held-out normal training images.",
            "supervised": "MVTec AD only labels defects in test/, so defective test images are split 60/20/20 (train/val/test) stratified by category and defect type. Negative (good) examples: train/good split 70/30 into train/val, and all test/good images held out for test. Supervised numbers are therefore NOT directly comparable with the official unsupervised protocol.",
            "fusion": f"Anomaly fusion: {cfg['anomaly']['fusion']['patchcore_weight']} * z(PatchCore) + {1 - cfg['anomaly']['fusion']['patchcore_weight']:.2f} * z(U-Net autoencoder); z-scores use each model's held-out normal calibration mean/std.",
            "metrics": "Image AUROC; image precision/recall/F1/specificity at the calibrated threshold (and best-F1 over all thresholds); pixel AUROC on sampled pixels (all/capped anomalous pixels + random normal pixels); AUPRO (per-region overlap, FPR<=0.3); segmentation micro Dice/IoU; YOLO micro P/R/F1 at IoU 0.5, mAP@0.5 and mAP@0.5:0.95 (greedy class-aware matching, boxes from mask connected components).",
        },
        "unsupervised": {
            "per_category": unsup_per_cat,
            "macro": unsup_macro,
            "n_categories": len(cats),
        },
        "supervised": {
            "segmentation": {"overall": seg_overall, "per_category": seg_per_cat},
            "detection": {"overall": det_overall, "per_category": det_per_cat},
        },
        "models": _model_metadata(cfg, cats, device, split),
        "system": {
            "fusion_weight_patchcore": cfg["anomaly"]["fusion"]["patchcore_weight"],
            "detection_conf": cfg["inference"]["detection_conf"],
            "detection_high_conf": cfg["inference"]["detection_high_conf"],
            "verdict_rule": "defect if fused anomaly z >= fused calibrated threshold OR any YOLO detection >= detection_high_conf",
        },
        "evaluation_seconds": round(time.perf_counter() - t0, 1),
    }

    save_json(res_dir / "metrics.json", report)
    _write_metrics_csv(report, res_dir / "metrics.csv")
    if verbose:
        print(f"[eval] saved {res_dir / 'metrics.json'} and metrics.csv ({report['evaluation_seconds']}s)")

    from . import figures as fig_mod
    from . import tables as table_mod

    table_mod.write_tables(report, res_dir / "tables.md")
    if make_figures:
        try:
            fig_mod.make_all_figures(cfg, report, device, res_dir / "figures")
        except Exception as exc:  # noqa: BLE001 - figures are optional, never lose the metrics
            print(f"[eval][warn] figure generation failed: {type(exc).__name__}: {exc}")
    return report
