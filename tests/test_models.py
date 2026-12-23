"""Unit tests for the model components (tiny tensors, CPU)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from defectlab.imaging import gaussian_blur, mask_to_boxes, topk_mean
from defectlab.models.autoencoder import AutoencoderDetector, preprocess_images
from defectlab.models.patchcore import FeatureExtractor, PatchCoreDetector, greedy_coreset
from defectlab.models.segmentation import SegmentationPredictor, remove_small_components
from defectlab.models.unet import UNet, UNetAutoencoder, count_parameters, reconstruction_anomaly_map, ssim_loss, ssim_map
from defectlab.models.yolo import YoloPredictor


def test_unet_and_autoencoder_shapes():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64)
    seg = UNet(in_channels=3, out_channels=1, base=8, depth=4)
    ae = UNetAutoencoder(in_channels=3, base=8, depth=4)
    assert seg(x).shape == (2, 1, 64, 64)
    y = ae(x)
    assert y.shape == x.shape
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    assert count_parameters(seg) > 0
    assert sum(p.numel() for p in seg.parameters() if p.requires_grad) == count_parameters(seg)


def test_ssim_and_reconstruction_map():
    torch.manual_seed(1)
    x = torch.rand(2, 3, 64, 64)
    same = ssim_map(x, x)
    assert same.shape == (2, 1, 64, 64)
    assert float(same.mean()) > 0.99
    assert float(ssim_loss(x, x)) < 1e-3
    other = torch.rand_like(x)
    assert float(ssim_loss(x, other)) > float(ssim_loss(x, x))
    amap = reconstruction_anomaly_map(x, x)
    assert amap.shape == (2, 64, 64) and float(amap.abs().max()) < 1e-3
    diff = reconstruction_anomaly_map(x, torch.zeros_like(x), ssim_weight=0.6)
    assert diff.shape == (2, 64, 64) and float(diff.min()) >= 0.0 and float(diff.max()) > 0.1


def test_greedy_coreset_selects_subset():
    torch.manual_seed(2)
    feats = torch.randn(200, 16)
    idx = greedy_coreset(feats, 25, seed=0)
    assert idx.shape == (25,)
    assert len(set(idx.tolist())) == 25
    assert int(idx.max()) < 200
    all_idx = greedy_coreset(feats, 500, seed=0)
    assert all_idx.shape == (200,)


def test_feature_extractor_output():
    fe, layers = "resnet18", ("layer2", "layer3")
    ext = FeatureExtractor(fe, layers)
    assert all(not p.requires_grad for p in ext.parameters())
    out = ext(torch.rand(2, 3, 64, 64))
    assert out.ndim == 3 and out.shape == (2, 64, 384)  # 8x8 pooled feature grid, 384 = 128 + 256 channels


def test_patchcore_fit_predict_save_load(tmp_path):
    rng = np.random.default_rng(0)
    clean = []
    for i in range(8):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        img[:, :, 0] = np.clip(170 + 20 * np.sin(np.linspace(0, 6.28, 64))[None, :], 0, 255)
        img = np.clip(img.astype(np.int32) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        clean.append(img)
    defect = clean[0].copy()
    defect[20:40, 20:40] = (10, 10, 10)
    model = PatchCoreDetector(backbone="resnet18", layers=("layer2", "layer3"), image_size=64, gaussian_sigma=2.0, topk_fraction=0.05, coreset_ratio=0.25, max_patches=300, seed=0)
    info = model.fit(clean[:6])
    assert info["grid"] == [8, 8]
    assert info["bank_size"] <= info["candidates"]
    cal = model.calibrate(clean[6:], quantile=0.99)
    assert cal["threshold"] >= 0.0 and cal["std"] > 0 and cal["map_norm"] > 0
    s_clean, m_clean = model.predict(clean[0])
    s_def, m_def = model.predict(defect)
    assert m_clean.shape == (64, 64) and m_def.dtype == np.float32
    assert s_def > s_clean
    # the strongest anomaly response is localised near the painted square
    hot = np.unravel_index(int(np.argmax(m_def)), m_def.shape)
    assert 14 <= hot[0] <= 46 and 14 <= hot[1] <= 46
    assert model.zscore(s_def) > model.threshold_z()

    path = tmp_path / "pc.pt"
    model.save(path)
    loaded = PatchCoreDetector.load(path, device="cpu")
    s2, m2 = loaded.predict(defect)
    assert np.isclose(s2, s_def, rtol=1e-4, atol=1e-5)
    assert np.allclose(m2, m_def, atol=1e-4)
    assert loaded.fit_info["bank_size"] == info["bank_size"]


def test_autoencoder_detector_calibration_and_roundtrip(tmp_path):
    torch.manual_seed(3)
    net = UNetAutoencoder(in_channels=3, base=8, depth=4)
    ckpt = {
        "kind": "unet_autoencoder",
        "config": {"image_size": 64, "base_channels": 8, "depth": 4, "ssim_weight": 0.6, "gaussian_sigma": 2.0, "topk_fraction": 0.1},
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "calibration": {},
    }
    det = AutoencoderDetector(ckpt, device="cpu")
    assert det.num_parameters == count_parameters(net)
    imgs = [np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8) for i in range(3)]
    cal = det.calibrate(imgs, quantile=0.99)
    assert cal["threshold"] >= 0 and "map_norm" in cal
    score, amap = det.predict(imgs[0])
    assert amap.shape == (64, 64) and amap.dtype == np.float32 and score >= 0
    det.save(tmp_path / "ae.pt")
    loaded = AutoencoderDetector.load(tmp_path / "ae.pt", device="cpu")
    s2, m2 = loaded.predict(imgs[0])
    assert np.isclose(score, s2, rtol=1e-4, atol=1e-5)
    assert np.allclose(amap, m2, atol=1e-5)
    assert "mean" in loaded.calibration


def test_preprocess_images():
    batch = preprocess_images([np.full((32, 48, 3), 128, dtype=np.uint8)], 64, torch.device("cpu"))
    assert batch.shape == (1, 3, 64, 64) and batch.dtype == torch.float32
    x = torch.rand(2, 3, 48, 48)
    assert ssim_map(x, x).shape == (2, 1, 48, 48)


def test_segmentation_predictor_roundtrip(tmp_path):
    torch.manual_seed(4)
    net = UNet(in_channels=3, out_channels=1, base=8, depth=4)
    ckpt = {
        "kind": "unet_segmentation",
        "config": {"image_size": 64, "base_channels": 8, "depth": 4, "threshold": 0.5, "min_area_ratio": 0.0002},
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "metrics": {},
    }
    path = tmp_path / "unet.pt"
    torch.save(ckpt, path)
    seg = SegmentationPredictor(path, device="cpu")
    img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    prob, mask = seg.predict(img)
    assert prob.shape == (60, 80) and prob.dtype == np.float32
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    assert mask.shape == (60, 80) and mask.dtype == bool


def test_segmentation_predictor_tiled(tmp_path):
    """Crop-trained checkpoints are applied with sliding-window tiling over a large image."""
    torch.manual_seed(5)
    net = UNet(in_channels=3, out_channels=1, base=8, depth=4)
    ckpt = {
        "kind": "unet_segmentation",
        "config": {
            "image_size": 32,
            "base_channels": 8,
            "depth": 4,
            "threshold": 0.5,
            "min_area_ratio": 0.0002,
            "crop_mode": True,
            "tiled": True,
        },
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "metrics": {},
    }
    path = tmp_path / "unet_tiled.pt"
    torch.save(ckpt, path)
    seg = SegmentationPredictor(path, device="cpu")
    assert seg.tiled is True
    img = np.random.default_rng(1).integers(0, 255, (100, 130, 3), dtype=np.uint8)
    prob = seg.predict_prob(img)
    assert prob.shape == (100, 130) and prob.dtype == np.float32
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0
    # every pixel must be covered by at least one tile
    assert np.isfinite(prob).all()
    single = seg.predict_prob(img, tiled=False)
    assert single.shape == (100, 130)


def test_remove_small_components():
    m = np.zeros((30, 30), dtype=np.uint8)
    m[2:4, 2:4] = 1  # 4 px
    m[10:20, 10:20] = 1  # 100 px
    out = remove_small_components(m, 10)
    assert out.dtype == bool and out.sum() == 100 and not out[2:4, 2:4].any()


def test_patchcore_detector_defaults():
    det = PatchCoreDetector(backbone="resnet18", image_size=32)
    assert det.backbone_name == "resnet18" and det.layers == ["layer2", "layer3"]
    assert det.bank is None
    try:
        det.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        raise AssertionError("expected RuntimeError before fit")
    except RuntimeError:
        pass


def test_yolo_parse_and_class_names():
    yolo = object.__new__(YoloPredictor)
    yolo.names = {0: "bottle__crack", 1: "screw__scratch_head", 2: "weird"}
    xyxy = torch.tensor([[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    conf = torch.tensor([0.6, 0.95, 0.3])
    cls = torch.tensor([0.0, 1.0, 2.0])
    fake = SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf, cls=cls))
    dets = yolo._parse(fake)
    assert [d["class_name"] for d in dets] == ["screw__scratch_head", "bottle__crack", "weird"]
    assert dets[0]["category"] == "screw" and dets[0]["defect_type"] == "scratch_head"
    assert dets[0]["bbox"] == [1.0, 2.0, 3.0, 4.0]
    assert dets[2]["defect_type"] == "weird"
    empty = SimpleNamespace(boxes=None)
    assert yolo._parse(empty) == []
    assert yolo._parse(SimpleNamespace(boxes=[])) == []
    assert yolo._parse(SimpleNamespace(boxes=SimpleNamespace(conf=torch.tensor([])))) == []


def test_imaging_helpers():
    m = np.zeros((40, 40), dtype=np.uint8)
    m[5:15, 10:30] = 1
    boxes = mask_to_boxes(m, min_area=5, expand=2)
    assert boxes == [[8, 3, 32, 17]]
    assert mask_to_boxes(np.zeros((10, 10), dtype=np.uint8)) == []
    arr = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert np.isclose(topk_mean(arr, 0.1), float(np.sort(arr.ravel())[-10:].mean()))
    blurred = gaussian_blur(arr, 1.0)
    assert blurred.shape == arr.shape and np.isclose(blurred.mean(), arr.mean(), rtol=1e-3)
