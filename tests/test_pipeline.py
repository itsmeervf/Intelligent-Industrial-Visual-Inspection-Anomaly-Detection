"""Integration test: tiny-checkpoint training -> fused inference pipeline -> unsupervised evaluation."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from defectlab.data.index import list_test
from defectlab.evaluation.evaluate import evaluate_unsupervised_category
from defectlab.models.autoencoder import AutoencoderDetector
from defectlab.models.patchcore import PatchCoreDetector
from defectlab.pipeline import InferencePipeline, display_heat_from_norm, mask_bbox
from defectlab.training.autoencoder import train_autoencoder
from defectlab.training.patchcore import fit_patchcore

CATEGORY = "widget"


def test_train_and_pipeline_end_to_end(tiny_cfg, tmp_path):
    device = torch.device("cpu")
    fit_patchcore(tiny_cfg, CATEGORY, device, verbose=False)
    train_autoencoder(tiny_cfg, CATEGORY, device, epochs=1, verbose=False)

    pc_path = tmp_path / "artifacts" / "anomaly" / "patchcore" / f"{CATEGORY}.pt"
    ae_path = tmp_path / "artifacts" / "anomaly" / "autoencoder" / f"{CATEGORY}.pt"
    assert pc_path.exists() and ae_path.exists()

    pipe = InferencePipeline(tiny_cfg, device="cpu")
    assert pipe.errors == []
    assert pipe.has_models_for(CATEGORY)
    assert not pipe.has_models_for("unknown")
    desc = pipe.describe()
    assert desc["ready"] is True
    assert desc["models"]["patchcore"]["available"] and desc["models"]["unet_autoencoder"]["available"]
    assert desc["models"]["unet_segmentation"]["available"] is False
    assert desc["models"]["yolo"]["available"] is False

    items = [it for it in list_test(tiny_cfg, CATEGORY) if not it["is_good"]]
    item = items[0]
    out_dir = tmp_path / "overlays"
    result = pipe.predict(
        item["image"],
        category=CATEGORY,
        filename=item["image"].name,
        ground_truth={"defect_type": item["defect"], "is_good": False, "mask_url": None},
        run_id="unit-test-run",
        save=True,
        overlay_dir=out_dir,
    )
    assert result["id"] == "unit-test-run"
    assert result["category"] == CATEGORY
    assert result["verdict"] in ("ok", "defect")
    assert result["image_size"] == [64, 64]
    anomaly = result["anomaly"]
    assert anomaly["available"] is True
    assert anomaly["models"]["patchcore"] is not None and anomaly["models"]["unet_autoencoder"] is not None
    assert anomaly["weights"] == {"patchcore": pytest.approx(0.65), "unet_autoencoder": pytest.approx(0.35)}
    assert anomaly["score"] == pytest.approx(0.65 * anomaly["models"]["patchcore"]["z"] + 0.35 * anomaly["models"]["unet_autoencoder"]["z"], rel=1e-6)
    assert anomaly["threshold"] == pytest.approx(0.65 * anomaly["models"]["patchcore"]["threshold_z"] + 0.35 * anomaly["models"]["unet_autoencoder"]["threshold_z"], rel=1e-6)
    assert anomaly["is_anomalous"] == (anomaly["score"] >= anomaly["threshold"])
    assert result["signals"]["anomaly"] == anomaly["is_anomalous"]
    assert result["signals"]["detection"] is False
    assert result["segmentation"]["available"] is False
    assert result["detections"] == []
    assert result["classification"]["source"] in ("anomaly", "verdict")
    if anomaly["is_anomalous"]:
        assert result["verdict"] == "defect" and result["classification"]["label"] == "unidentified anomaly"
    else:
        assert result["verdict"] == "ok" and result["classification"]["label"] == "good"
    assert result["ground_truth"]["expected_verdict"] == "defect"
    assert result["ground_truth"]["verdict_correct"] == (result["verdict"] == "defect")
    assert result["latency_ms"]["total"] > 0

    overlays = result["overlays"]
    assert overlays["combined"] == "/media/inference/unit-test-run_combined.png"
    assert overlays["heatmap"] is not None and overlays["original"] is not None
    assert overlays["segmentation"] is None
    for name in ("combined", "heatmap", "original", "detection"):
        assert (out_dir / f"unit-test-run_{name}.png").exists()

    with pytest.raises(ValueError):
        pipe.predict(item["image"], category="nope")

    # evaluation helpers on the same tiny detectors
    pc = PatchCoreDetector.load(pc_path, device="cpu")
    ae = AutoencoderDetector.load(ae_path, device="cpu")
    res = evaluate_unsupervised_category(tiny_cfg, CATEGORY, pc, ae, seed=0)
    for model in ("patchcore", "unet_autoencoder", "fusion"):
        assert res[model]["n_test"] == 16
        assert res[model]["n_good"] == 4 and res[model]["n_defect"] == 12
        assert 0.0 <= res[model]["image_auroc"] <= 1.0
        assert 0.0 <= res[model]["pixel_auroc"] <= 1.0
        assert 0.0 <= res[model]["aupro"] <= 1.0
        assert 0.0 <= res[model]["image_f1"] <= 1.0
        assert res[model]["pixel_best_iou"] is None or 0.0 <= res[model]["pixel_best_iou"] <= 1.0
    assert len(res["fusion"]["scores_good"]) == 4 and len(res["fusion"]["scores_defect"]) == 12


def test_display_helpers():
    norm = np.array([[0.0, 1.0, 6.0, 50.0]], dtype=np.float32)
    heat = display_heat_from_norm(norm)
    assert heat.shape == norm.shape and float(heat.min()) == 0.0 and float(heat.max()) == pytest.approx(1.0)
    assert mask_bbox(np.zeros((5, 5), dtype=np.uint8)) is None
    m = np.zeros((5, 5), dtype=np.uint8)
    m[1:3, 2:4] = 1
    assert mask_bbox(m) == [2, 1, 4, 3]
