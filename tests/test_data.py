"""Tests for dataset layout helpers, the supervised split and torch datasets."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from defectlab.data.dataset import GoodImageDataset, SupervisedSegDataset, load_mask_np, load_rgb_np, normalize_chw
from defectlab.data.download import map_to_official_layout, verify_dataset
from defectlab.data.index import build_supervised_split, class_names, compute_supervised_split, defect_types, list_test, list_train_good

CATEGORY = "widget"


def test_map_to_official_layout():
    assert map_to_official_layout("images/train/bottle/good/000.png") == Path("bottle/train/good/000.png")
    assert map_to_official_layout("images/test/bottle/crack/001.png") == Path("bottle/test/crack/001.png")
    assert map_to_official_layout("masks/test/bottle/crack/001_mask.png") == Path("bottle/ground_truth/crack/001_mask.png")
    assert map_to_official_layout("images/train/bottle/broken/000.png") is None  # train must be good
    assert map_to_official_layout("masks/test/bottle/crack/001.png") is None  # mask naming
    assert map_to_official_layout("README.md") is None


def test_verify_dataset_on_tiny(tiny_cfg, tiny_dataset):
    st = verify_dataset(tiny_cfg, [CATEGORY])
    assert st["complete"] is True
    assert st["images_train_good"] == 14
    assert st["images_test_good"] == 4
    assert st["images_test_defect"] == 12
    assert st["masks"] == 12
    assert set(st["categories"][CATEGORY]["defects"]) == {"crack", "stain"}


def test_index_helpers(tiny_cfg):
    assert len(list_train_good(tiny_cfg, CATEGORY)) == 14
    assert defect_types(tiny_cfg, CATEGORY) == ["crack", "stain"]
    items = list_test(tiny_cfg, CATEGORY)
    assert len(items) == 16
    defects = [it for it in items if not it["is_good"]]
    assert len(defects) == 12
    assert all(it["mask"] is not None and it["mask"].exists() for it in defects)
    assert all(it["mask"] is None for it in items if it["is_good"])
    assert class_names(tiny_cfg) == ["widget__crack", "widget__stain"]


def test_supervised_split_is_stratified_and_deterministic(tiny_cfg):
    a = compute_supervised_split(tiny_cfg)
    b = compute_supervised_split(tiny_cfg)
    cats = a["categories"][CATEGORY]
    for key in ("train", "val", "test", "good_train", "good_val", "good_test"):
        assert [it["image"] for it in cats[key]] == [it["image"] for it in b["categories"][CATEGORY][key]]
    # every defect type appears in train, val and test (stratified by defect type)
    for part in ("train", "val", "test"):
        assert {it["defect"] for it in cats[part]} == {"crack", "stain"}
    assert len(cats["train"]) == 8 and len(cats["val"]) == 2 and len(cats["test"]) == 2  # 6 per defect -> 4/1/1
    assert len(cats["good_train"]) + len(cats["good_val"]) == 14
    assert len(cats["good_test"]) == 4
    all_paths = [it["image"] for part in cats.values() for it in part]
    assert len(all_paths) == len(set(all_paths))  # no image leaks between parts
    assert all(it["mask"] is not None for part in ("train", "val", "test") for it in cats[part])

    # the split is cached and the cache is reused
    written = build_supervised_split(tiny_cfg)
    assert set(written["meta"]["categories"]) == {CATEGORY}
    assert (Path(tiny_cfg["runtime"]["artifacts_dir"]) / "splits.json").exists()


def test_torch_datasets(tiny_cfg, tiny_dataset):
    img = load_rgb_np(tiny_dataset / CATEGORY / "train" / "good" / "000.png")
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    mask = load_mask_np(tiny_dataset / CATEGORY / "ground_truth" / "crack" / "000_mask.png")
    assert mask.shape == (64, 64) and set(np.unique(mask).tolist()) <= {0, 1} and mask.sum() > 0
    x = normalize_chw(img)
    assert x.shape == (3, 64, 64) and x.dtype == torch.float32

    ds = GoodImageDataset([img, img], image_size=32, augment=True, seed=1)
    out = ds[0]
    assert out.shape == (3, 32, 32) and out.dtype == torch.float32

    split = compute_supervised_split(tiny_cfg)["categories"][CATEGORY]
    items = split["train"] + split["good_train"]
    sds = SupervisedSegDataset(items, tiny_dataset, image_size=48, train=True, seed=3)
    xs, ys = sds[0]
    assert xs.shape == (3, 48, 48) and ys.shape == (1, 48, 48)
    assert ys.dtype == torch.float32 and set(torch.unique(ys).tolist()) <= {0.0, 1.0}
    # good images have empty masks
    good = [it for it in items if it["defect"] == "good"]
    xg, yg = SupervisedSegDataset(good, tiny_dataset, image_size=48, train=False)[0]
    assert yg.sum() == 0


def test_crop_dataset_and_unit_autoencoder_targets(tiny_cfg, tiny_dataset):
    """Native-resolution crop mode keeps the defect inside deterministic validation crops."""
    split = compute_supervised_split(tiny_cfg)["categories"][CATEGORY]
    defects = split["val"] or split["test"]
    assert defects, "synthetic split must contain defect images"
    crop = 48
    ds = SupervisedSegDataset(defects, tiny_dataset, image_size=crop, train=False, seed=0, crop_mode=True)
    x, y = ds[0]
    assert x.shape == (3, crop, crop) and y.shape == (1, crop, crop)
    assert y.sum() > 0  # the defect is centred in the validation crop
    train_ds = SupervisedSegDataset(defects, tiny_dataset, image_size=crop, train=True, seed=0, crop_mode=True)
    xt, yt = train_ds[0]
    assert xt.shape == (3, crop, crop) and yt.shape == (1, crop, crop)

    # hard-example crops honour item["crop"] = [cy, cx] (fixed crop centre)
    crop_a = dict(defects[0], crop=[16.0, 16.0])
    crop_b = dict(defects[0], crop=[40.0, 40.0])
    xa = SupervisedSegDataset([crop_a], tiny_dataset, image_size=crop, train=False, seed=0, crop_mode=True)[0][0]
    xb = SupervisedSegDataset([crop_b], tiny_dataset, image_size=crop, train=False, seed=0, crop_mode=True)[0][0]
    assert xa.shape == xb.shape == (3, crop, crop) and not torch.allclose(xa, xb)

    img = load_rgb_np(tiny_dataset / CATEGORY / "train" / "good" / "000.png")
    unit = GoodImageDataset([img], image_size=32, augment=False, imagenet=False)[0]
    assert float(unit.min()) >= 0.0 and float(unit.max()) <= 1.0
