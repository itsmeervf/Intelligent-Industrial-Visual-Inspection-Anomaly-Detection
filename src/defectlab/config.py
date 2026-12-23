"""Configuration loading and path helpers.

The defaults live in ``configs/default.yaml``. This module embeds the same
defaults so the package still works when the YAML file is missing, then
deep-merges any user overrides on top.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("DEFECTLAB_ROOT", Path(__file__).resolve().parents[2])).resolve()

DEFAULTS: dict[str, Any] = {
    "project": "DefectLab",
    "seed": 42,
    "data": {
        "root": "data/mvtec_ad",
        "categories": ["bottle", "capsule", "hazelnut", "leather", "metal_nut", "screw"],
        "source": "huggingface",
        "hf_repo": "TheoM55/mvtec_anomaly_detection",
        "download_workers": 12,
        "split": {
            "train": 0.6,
            "val": 0.2,
            "test": 0.2,
            "seed": 42,
            "good_train_ratio": 0.7,
        },
    },
    "runtime": {
        "device": "auto",
        "num_workers": 0,
        "artifacts_dir": "artifacts",
        "results_dir": "results",
    },
    "anomaly": {
        "patchcore": {
            "backbone": "wide_resnet50_2",
            "image_size": 256,
            "layers": ["layer2", "layer3"],
            "coreset_ratio": 0.1,
            "max_patches": 60000,
            "bank_fraction": 0.8,
            "threshold_quantile": 0.99,
            "topk_fraction": 0.01,
            "gaussian_sigma": 4.0,
        },
        "autoencoder": {
            "image_size": 256,
            "base_channels": 32,
            "epochs": 50,
            "batch_size": 16,
            "lr": 0.001,
            "ssim_weight": 0.6,
            "calib_fraction": 0.15,
            "threshold_quantile": 0.99,
            "topk_fraction": 0.01,
            "gaussian_sigma": 4.0,
        },
        "fusion": {"patchcore_weight": 0.65},
    },
    "segmentation": {
        "image_size": 512,
        "base_channels": 32,
        "epochs": 60,
        "batch_size": 8,
        "lr": 0.0003,
        "weight_decay": 0.0001,
        "bce_weight": 1.0,
        "dice_weight": 1.0,
        "pos_weight": 3.0,
        "patience": 15,
        "min_area_ratio": 0.0002,
    },
    "detection": {
        "model": "yolo11s.pt",
        "imgsz": 512,
        "epochs": 80,
        "batch": 16,
        "workers": 2,
        "patience": 30,
        "conf": 0.25,
        "iou": 0.6,
        "min_component_area": 10,
    },
    "inference": {
        "detection_conf": 0.25,
        "detection_high_conf": 0.5,
        "seg_threshold": 0.5,
        "heatmap_alpha": 0.45,
    },
}

ALL_CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Load the YAML config merged on top of the embedded defaults."""
    cfg = copy.deepcopy(DEFAULTS)
    cfg_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            user_cfg = yaml.safe_load(fh) or {}
        cfg = deep_merge(cfg, user_cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def path_from_root(cfg: dict, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p)


def data_root(cfg: dict) -> Path:
    return path_from_root(cfg, cfg["data"]["root"])


def artifacts_dir(cfg: dict) -> Path:
    return path_from_root(cfg, cfg["runtime"]["artifacts_dir"])


def results_dir(cfg: dict) -> Path:
    return path_from_root(cfg, cfg["runtime"]["results_dir"])


def categories(cfg: dict) -> list[str]:
    return list(cfg["data"]["categories"])
