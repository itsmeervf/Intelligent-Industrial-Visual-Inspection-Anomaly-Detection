"""Unit tests for the metric implementations."""
from __future__ import annotations

import numpy as np

from defectlab.metrics import (
    AuproAccumulator,
    PixelMetricAccumulator,
    best_f1_threshold,
    box_iou,
    classification_report_from_detections,
    counts_to_scores,
    detection_report,
    image_auroc,
    mask_counts,
    match_image,
    threshold_metrics,
)


def test_image_auroc_perfect_and_degenerate():
    assert image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert image_auroc([0, 1], [0.5, 0.5]) == 0.5
    assert image_auroc([1, 1], [0.2, 0.3]) is None
    assert image_auroc([], []) is None


def test_threshold_metrics_confusion_counts():
    labels = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.6, 0.55, 0.9]
    m = threshold_metrics(labels, scores, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 0)
    assert np.isclose(m["precision"], 2 / 3)
    assert m["recall"] == 1.0
    assert np.isclose(m["specificity"], 2 / 3)
    assert np.isclose(m["f1"], 0.8)
    assert np.isclose(m["balanced_accuracy"], (1.0 + 2 / 3) / 2)


def test_best_f1_threshold_separable():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.05, 0.2, 0.3, 0.6, 0.8, 0.95]
    bf = best_f1_threshold(labels, scores)
    assert bf["f1"] == 1.0
    assert bf["precision"] == 1.0 and bf["recall"] == 1.0
    assert 0.3 < bf["threshold"] <= 0.6


def test_best_f1_threshold_degenerate():
    assert best_f1_threshold([0, 0], [0.1, 0.2])["f1"] is None
    assert best_f1_threshold([1, 1], [0.1, 0.2])["f1"] is None


def test_pixel_accumulator_and_aupro_on_separable_maps():
    rng = np.random.default_rng(0)
    acc = PixelMetricAccumulator(seed=0)
    aupro = AuproAccumulator()
    for _ in range(3):
        gt = np.zeros((48, 48), dtype=np.uint8)
        gt[10:20, 12:26] = 1
        gt[30:36, 30:40] = 1
        amap = rng.normal(0.0, 0.1, size=(48, 48)).astype(np.float32)
        amap[gt > 0] += 1.0
        acc.update(amap, gt)
        aupro.update(amap, gt)
    px = acc.compute()
    assert px["pixel_auroc"] == 1.0
    assert px["pixel_best_f1"] == 1.0
    assert px["pixel_best_iou"] == 1.0
    pro = aupro.compute()
    assert pro is not None and pro > 0.95


def test_aupro_empty_inputs():
    assert AuproAccumulator().compute() is None


def test_mask_counts_and_scores():
    target = np.zeros((10, 10), dtype=np.uint8)
    target[2:5, 2:5] = 1  # 9 px
    pred = np.zeros((10, 10), dtype=bool)
    pred[2:5, 2:5] = True
    pred[7, 7] = True  # one false positive pixel
    tp, fp, fn = mask_counts(pred, target)
    assert (tp, fp, fn) == (9, 1, 0)
    sc = counts_to_scores(tp, fp, fn)
    assert np.isclose(sc["precision"], 0.9)
    assert sc["recall"] == 1.0
    assert np.isclose(sc["dice"], 18 / 19)


def test_box_iou_and_matching():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert np.isclose(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)
    # greedy class-aware matching: class mismatch is never a TP
    m = match_image([[0, 0, 10, 10]], [0], [[0, 0, 10, 10], [1, 1, 11, 11]], [1, 0], [0.9, 0.8], 0.5)
    assert m["tp_flags"].tolist() == [False, True]
    assert m["fn"] == 0
    assert m["n_gt"] == 1


def test_detection_report_perfect_and_imperfect():
    gt = [{"boxes": [[0, 0, 10, 10], [20, 20, 40, 40]], "labels": [0, 0]}, {"boxes": [[5, 5, 15, 15]], "labels": [1]}]
    pred = [
        [{"bbox": [0, 0, 10, 10], "label": 0, "score": 0.9}, {"bbox": [20, 20, 40, 40], "label": 0, "score": 0.8}],
        [{"bbox": [5, 5, 15, 15], "label": 1, "score": 0.7}],
    ]
    rep = detection_report(gt, pred)
    assert rep["tp"] == 3 and rep["fp"] == 0 and rep["fn"] == 0
    assert rep["precision"] == 1.0 and rep["recall"] == 1.0 and rep["f1"] == 1.0
    assert np.isclose(rep["mAP50"], 1.0)
    assert np.isclose(rep["mAP50_95"], 1.0)

    # add a false positive and a missed, misclassified object
    pred2 = [
        [{"bbox": [0, 0, 10, 10], "label": 0, "score": 0.9}, {"bbox": [60, 60, 63, 63], "label": 0, "score": 0.4}],
        [{"bbox": [5, 5, 15, 15], "label": 0, "score": 0.3}],
    ]
    rep2 = detection_report(gt, pred2)
    assert rep2["tp"] == 1 and rep2["fp"] == 2 and rep2["fn"] == 2
    assert 0.0 < rep2["mAP50"] < 1.0


def test_classification_report_from_detections():
    rep = classification_report_from_detections(
        gt_defects=["crack", "crack", "stain", "hole"],
        top1_preds=["crack", "stain", "stain", None],
        pred_counts=[1, 1, 2, 0],
    )
    assert rep["n_defect_images"] == 4
    assert np.isclose(rep["defect_detection_rate"], 0.75)
    assert np.isclose(rep["defect_type_accuracy"], 0.5)
    assert np.isclose(rep["defect_type_accuracy_given_detected"], 2 / 3)
