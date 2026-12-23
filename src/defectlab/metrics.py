"""Evaluation metrics: image/pixel anomaly metrics, AUPRO, segmentation and detection scores."""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

_EPS = 1e-9


def safe_float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(v) or np.isinf(v)) else v


def image_auroc(labels: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float | None:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def threshold_metrics(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels).astype(int)
    s = np.asarray(scores, dtype=np.float64)
    pred = (s >= float(threshold)).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)  # sensitivity / defect recall
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, _EPS)
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "balanced_accuracy": float(0.5 * (recall + specificity)),
    }


def best_f1_threshold(labels, scores) -> dict:
    """Sweep all candidate thresholds (exact, vectorised) and return the best-F1 operating point."""
    y = np.asarray(labels).astype(np.int8)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if y.size == 0 or n_pos == 0 or n_pos == y.size:
        return {"threshold": None, "f1": None, "precision": None, "recall": None}
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    distinct = np.r_[s_sorted[:-1] != s_sorted[1:], True]
    idx = np.flatnonzero(distinct)
    tp_d, fp_d, s_d = tp[idx], fp[idx], s_sorted[idx]
    precision = tp_d / np.maximum(tp_d + fp_d, 1)
    recall = tp_d / n_pos
    f1 = 2 * precision * recall / np.maximum(precision + recall, _EPS)
    k = int(np.argmax(f1))
    return {
        "threshold": float(s_d[k]),
        "f1": float(f1[k]),
        "precision": float(precision[k]),
        "recall": float(recall[k]),
    }


class PixelMetricAccumulator:
    """Collects sampled pixels (all/most anomalous + random normal) for pixel-level metrics."""

    def __init__(self, max_pos_per_image: int = 4000, neg_ratio: float = 3.0, max_neg_per_image: int = 12000, seed: int = 0) -> None:
        self.max_pos = int(max_pos_per_image)
        self.neg_ratio = float(neg_ratio)
        self.max_neg = int(max_neg_per_image)
        self.rng = np.random.default_rng(seed)
        self._scores: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []

    def update(self, anomaly_map: np.ndarray, gt_mask: np.ndarray) -> None:
        gt = np.asarray(gt_mask) > 0
        scores = np.asarray(anomaly_map, dtype=np.float32)
        pos = np.flatnonzero(gt.ravel())
        neg = np.flatnonzero(~gt.ravel())
        if pos.size > 0:
            if pos.size > self.max_pos:
                pos = self.rng.choice(pos, size=self.max_pos, replace=False)
        n_neg = int(min(neg.size, self.max_neg, max(1, int(pos.size * self.neg_ratio)) if pos.size else self.max_neg))
        neg = self.rng.choice(neg, size=n_neg, replace=False) if neg.size > n_neg else neg
        flat = scores.ravel()
        idx = np.concatenate([pos, neg])
        lab = np.concatenate([np.ones(pos.size, dtype=np.uint8), np.zeros(neg.size, dtype=np.uint8)])
        self._scores.append(flat[idx])
        self._labels.append(lab)

    def compute(self) -> dict:
        if not self._scores:
            return {"pixel_auroc": None, "pixel_best_f1": None, "pixel_best_iou": None, "pixel_best_dice": None, "pixel_best_threshold": None}
        y = np.concatenate(self._labels).astype(int)
        s = np.concatenate(self._scores).astype(np.float64)
        auroc = image_auroc(y, s)
        best = best_f1_threshold(y, s)
        f1 = best["f1"]
        iou = None if f1 is None else float(f1 / (2.0 - f1)) if f1 > 0 else 0.0
        return {
            "pixel_auroc": auroc,
            "pixel_best_f1": f1,
            "pixel_best_iou": iou,
            "pixel_best_dice": f1,
            "pixel_best_threshold": best["threshold"],
            "pixel_precision": best["precision"],
            "pixel_recall": best["recall"],
        }


class AuproAccumulator:
    """Area under the PRO (per-region overlap) curve up to FPR = 0.3, averaged over defect images.

    Implements the MVTec AD AUPRO metric: for each connected component of the
    ground-truth mask, the overlap at a threshold is the fraction of the
    component covered by the thresholded anomaly map. The per-image curve is
    interpolated on a common FPR grid and averaged across images before
    integration.
    """

    def __init__(self, max_fpr: float = 0.3, n_grid: int = 61, max_side: int = 512, seed: int = 0) -> None:
        self.max_fpr = float(max_fpr)
        self.grid = np.linspace(0.0, self.max_fpr, int(n_grid))
        self.targets = np.linspace(0.0, self.max_fpr, 31)
        self.max_side = int(max_side)
        self.pro_sum = np.zeros_like(self.grid)
        self.count = 0

    def update(self, anomaly_map: np.ndarray, gt_mask: np.ndarray) -> None:
        gt = (np.asarray(gt_mask) > 0).astype(np.uint8)
        if gt.max() == 0:
            return
        scores = np.asarray(anomaly_map, dtype=np.float32)
        h, w = gt.shape
        if max(h, w) > self.max_side:
            scale = self.max_side / float(max(h, w))
            new = (max(1, int(round(h * scale))), max(1, int(round(w * scale))))
            scores = cv2.resize(scores, (new[1], new[0]), interpolation=cv2.INTER_AREA)
            gt = (cv2.resize(gt, (new[1], new[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            if gt.max() == 0:
                return
        n, labels = cv2.connectedComponents(gt, connectivity=8)
        comp_masks = [labels == i for i in range(1, n)]
        if not comp_masks:
            return
        # per-component pixel scores
        comp_scores = [scores[m] for m in comp_masks]
        normal = scores[gt == 0]
        if normal.size == 0:
            return
        # thresholds via normal-score quantiles for each target FPR
        t_fpr = np.clip(self.targets, 1e-6, 1.0)
        thr = np.quantile(normal, 1.0 - t_fpr)
        actual_fpr = np.array([float((normal >= t).mean()) for t in thr])
        pro_vals = np.array([float(np.mean([(cs >= t).mean() for cs in comp_scores])) for t in thr])
        order = np.argsort(actual_fpr, kind="mergesort")
        fa, pv = actual_fpr[order], pro_vals[order]
        fa = np.r_[0.0, fa]
        pv = np.r_[pv[0] if pv.size else 0.0, pv]
        # make fpr strictly increasing for interpolation
        keep = np.r_[True, np.diff(fa) > 1e-12]
        fa, pv = fa[keep], pv[keep]
        curve = np.interp(self.grid, fa, pv, left=pv[0], right=pv[-1])
        self.pro_sum += curve
        self.count += 1

    def compute(self) -> float | None:
        if self.count == 0:
            return None
        curve = self.pro_sum / self.count
        area = float(np.trapezoid(curve, self.grid) / self.max_fpr) if hasattr(np, "trapezoid") else float(np.trapz(curve, self.grid) / self.max_fpr)
        return area


# --------------------------------------------------------------------------- #
# Segmentation metrics
# --------------------------------------------------------------------------- #

def mask_counts(pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int]:
    p = np.asarray(pred) > 0
    t = np.asarray(target) > 0
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return tp, fp, fn


def counts_to_scores(tp: int, fp: int, fn: int) -> dict:
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"dice": float(dice), "iou": float(iou), "precision": float(precision), "recall": float(recall)}


# --------------------------------------------------------------------------- #
# Detection metrics (class-aware box matching)
# --------------------------------------------------------------------------- #

def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / max(area_a + area_b - inter, 1e-9))


def match_image(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, iou_thr: float) -> dict:
    """Greedy class-aware matching for one image; returns per-prediction TP flags and FN count."""
    pred_order = np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="mergesort") if len(pred_scores) else []
    matched_gt: set[int] = set()
    tp_flags = np.zeros(len(pred_boxes), dtype=bool)
    for pi in pred_order:
        best_iou, best_gi = float(iou_thr), -1
        for gi in range(len(gt_boxes)):
            if gi in matched_gt or int(gt_labels[gi]) != int(pred_labels[pi]):
                continue
            iou = box_iou(pred_boxes[pi], gt_boxes[gi])
            if iou >= best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0:
            matched_gt.add(best_gi)
            tp_flags[int(pi)] = True
    return {"tp_flags": tp_flags, "fn": len(gt_boxes) - len(matched_gt), "n_gt": len(gt_boxes)}


def _average_precision(recall: np.ndarray, precision: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return 0.0
    mrec = np.r_[0.0, recall, 1.0]
    mpre = np.r_[0.0, precision, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    widths = mrec[idx + 1] - mrec[idx]
    return float((widths * mpre[idx + 1]).sum())


def detection_report(
    gt_records: list[dict],
    pred_records: list[list[dict]],
    iou_thresholds: tuple[float, ...] = tuple(np.round(np.arange(0.5, 1.0, 0.05), 2)),
    class_ids: list[int] | None = None,
) -> dict:
    """Compute micro precision/recall/F1 at IoU 0.5 and mAP@0.5 / mAP@0.5:0.95.

    ``gt_records[i] = {"boxes": [...], "labels": [...]}``
    ``pred_records[i] = [{"bbox": [...], "label": int, "score": float}, ...]``
    """
    n_images = len(gt_records)
    if class_ids is None:
        ids = set()
        for rec in gt_records:
            ids.update(int(v) for v in rec["labels"])
        for preds in pred_records:
            ids.update(int(p["label"]) for p in preds)
        class_ids = sorted(ids)

    def per_class_ap(recs, iou_thr: float) -> tuple[dict[int, float], int, int, int, int]:
        matched = [match_image(r["boxes"], r["labels"], [p["bbox"] for p in preds], [p["label"] for p in preds], [p["score"] for p in preds], iou_thr) for r, preds in zip(recs, pred_records)]
        # collect per-class predictions and gt counts
        per_class: dict[int, list[tuple[float, bool]]] = {c: [] for c in class_ids}
        n_gt: dict[int, int] = {c: 0 for c in class_ids}
        for rec, preds, m in zip(recs, pred_records, matched):
            for lab in rec["labels"]:
                n_gt[int(lab)] = n_gt.get(int(lab), 0) + 1
            for pred, is_tp in zip(preds, m["tp_flags"].tolist()):
                per_class.setdefault(int(pred["label"]), []).append((float(pred["score"]), bool(is_tp)))
        aps: dict[int, float] = {}
        total_tp = total_fp = total_fn = 0
        for c, entries in per_class.items():
            gt_c = n_gt.get(c, 0)
            entries_sorted = sorted(entries, key=lambda e: -e[0])
            tp = np.cumsum([1 if e[1] else 0 for e in entries_sorted], dtype=np.float64) if entries_sorted else np.array([])
            fp = np.cumsum([0 if e[1] else 1 for e in entries_sorted], dtype=np.float64) if entries_sorted else np.array([])
            if gt_c == 0 and not entries_sorted:
                continue
            if entries_sorted:
                recall = tp / max(gt_c, 1)
                precision = tp / np.maximum(tp + fp, 1e-9)
                aps[c] = _average_precision(recall, precision, gt_c)
            else:
                aps[c] = 0.0
            total_tp += int(tp[-1]) if entries_sorted else 0
            total_fp += int(fp[-1]) if entries_sorted else 0
            total_fn += gt_c - (int(tp[-1]) if entries_sorted else 0)
        return aps, total_tp, total_fp, total_fn, sum(n_gt.values())

    aps_at: dict[float, dict[int, float]] = {}
    micro: dict = {}
    for thr in iou_thresholds:
        aps, tp, fp, fn, n_gt_total = per_class_ap(gt_records, float(thr))
        aps_at[float(thr)] = aps
        if abs(float(thr) - 0.5) < 1e-9:
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            micro = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "n_gt": n_gt_total,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(2 * precision * recall / max(precision + recall, 1e-9)),
            }
    present = [c for c in class_ids if any(c in aps_at[t] for t in aps_at) and (c in aps_at[float(iou_thresholds[0])])]
    # mAP over classes that exist in the ground truth (classes without GT are ignored, as in COCO)
    gt_classes = sorted({int(l) for rec in gt_records for l in rec["labels"]})
    map_per_thr = {}
    for thr, aps in aps_at.items():
        vals = [aps[c] for c in gt_classes if c in aps]
        map_per_thr[thr] = float(np.mean(vals)) if vals else None
    map50 = map_per_thr.get(0.5)
    map50_95_vals = [v for v in map_per_thr.values() if v is not None]
    return {
        **micro,
        "mAP50": map50,
        "mAP50_95": float(np.mean(map50_95_vals)) if map50_95_vals else None,
        "per_class_ap50": {str(c): aps_at.get(0.5, {}).get(c) for c in class_ids if c in aps_at.get(0.5, {})},
        "n_images": n_images,
    }


def classification_report_from_detections(gt_defects: list[str], top1_preds: list[str | None], pred_counts: list[int]) -> dict:
    """Defect-type classification from YOLO detections (good images handled separately)."""
    n = len(gt_defects)
    detected = [c > 0 for c in pred_counts]
    correct = [p is not None and p == g for p, g in zip(top1_preds, gt_defects)]
    n_det = sum(detected)
    n_correct = sum(correct)
    return {
        "n_defect_images": n,
        "defect_detection_rate": float(n_det / n) if n else None,
        "defect_type_accuracy": float(n_correct / n) if n else None,
        "defect_type_accuracy_given_detected": float(n_correct / n_det) if n_det else None,
        "n_detected": n_det,
        "n_correct_type": n_correct,
    }
