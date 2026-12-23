"""Image helpers (PIL / numpy / OpenCV). RGB is the convention everywhere."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def to_pil_rgb(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def image_to_rgb_np(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Return HxWx3 uint8 RGB."""
    return np.asarray(to_pil_rgb(image), dtype=np.uint8).copy()


def resize_rgb(arr: np.ndarray, size_hw: tuple[int, int], interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    h, w = size_hw
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr
    return cv2.resize(arr, (w, h), interpolation=interpolation)


def resize_map(arr: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Resize a float anomaly map to ``size_hw`` (H, W) with bilinear interpolation."""
    h, w = size_hw
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr.astype(np.float32, copy=False)
    return cv2.resize(arr.astype(np.float32, copy=False), (w, h), interpolation=cv2.INTER_LINEAR)


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return arr.astype(np.float32, copy=False)
    return cv2.GaussianBlur(arr.astype(np.float32, copy=False), (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))


def topk_mean(arr: np.ndarray, fraction: float) -> float:
    """Mean of the largest ``fraction`` of values (PatchCore image score)."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0.0
    k = max(1, int(round(flat.size * float(fraction))))
    k = min(k, flat.size)
    top = np.partition(flat, flat.size - k)[flat.size - k :]
    return float(top.mean())


def normalize_map(anomaly_map: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map raw anomaly scores to [0, 1] using calibration references."""
    span = max(float(hi) - float(lo), 1e-6)
    return np.clip((anomaly_map.astype(np.float32) - float(lo)) / span, 0.0, 1.5)


def mask_to_boxes(mask: np.ndarray, min_area: int = 10, expand: int = 2) -> list[list[int]]:
    """Connected components of a binary mask → list of [x1, y1, x2, y2] boxes (pixel coords)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = m.shape[:2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes: list[list[int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < int(min_area):
            continue
        boxes.append(
            [
                max(0, x - expand),
                max(0, y - expand),
                min(w, x + bw + expand),
                min(h, y + bh + expand),
            ]
        )
    return boxes


def boxes_to_mask(boxes: list[list[int]], size_hw: tuple[int, int]) -> np.ndarray:
    h, w = size_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))] = 1
    return mask


def min_area_px(size_hw: tuple[int, int], ratio: float) -> int:
    h, w = size_hw
    return max(1, int(round(h * w * float(ratio))))
