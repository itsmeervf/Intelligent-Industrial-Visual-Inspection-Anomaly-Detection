"""Visualisation helpers: heatmaps, mask and bounding-box overlays (RGB uint8 in/out)."""
from __future__ import annotations

import cv2
import numpy as np

# RGB colours
CYAN = (34, 211, 238)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
EMERALD = (52, 211, 153)
WHITE = (248, 250, 252)


def _font_scale(shape_hw: tuple[int, int]) -> float:
    h, w = shape_hw
    return float(max(0.42, min(1.0, min(h, w) / 1000.0)))


def colorize_heatmap(heat: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Map a float heatmap in [0, 1] to RGB uint8."""
    h8 = np.clip(np.asarray(heat, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(h8, colormap)  # BGR
    return colored[:, :, ::-1].copy()


def heatmap_overlay(
    image_rgb: np.ndarray, heat_norm: np.ndarray, alpha: float = 0.45, colormap: int = cv2.COLORMAP_INFERNO
) -> np.ndarray:
    """Overlay a [0, 1]-normalised heatmap on an RGB image; near-zero areas stay untouched."""
    img = image_rgb.astype(np.float32)
    colored = colorize_heatmap(np.clip(heat_norm, 0.0, 1.0), colormap).astype(np.float32)
    weight = (alpha * np.clip(heat_norm * 2.5, 0.0, 1.0))[..., None]
    out = img * (1.0 - weight) + colored * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_overlay(
    image_rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = CYAN, alpha: float = 0.40, contour: bool = True
) -> np.ndarray:
    """Overlay a binary mask (fill + contour) on an RGB image."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.max() == 0:
        return image_rgb.copy()
    out = image_rgb.astype(np.float32)
    col = np.asarray(color, dtype=np.float32)
    fill = m.astype(np.float32)[..., None] * alpha
    out = out * (1.0 - fill) + col * fill
    out = np.clip(out, 0, 255).astype(np.uint8)
    if contour:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = max(1, int(round(min(out.shape[:2]) / 350)))
        cv2.drawContours(out, contours, -1, color, thickness, lineType=cv2.LINE_AA)
    return out


def _draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = img.shape[:2]
    x0 = int(max(0, min(x, w - tw - 6)))
    y0 = int(max(th + 6, y))
    cv2.rectangle(img, (x0, y0 - th - baseline - 6), (x0 + tw + 6, y0 + 2), (15, 18, 24), -1)
    cv2.rectangle(img, (x0, y0 - th - baseline - 6), (x0 + 6, y0 + 2), color, -1)
    cv2.putText(img, text, (x0 + 9, y0 - baseline - 1), font, scale, (248, 250, 252), thickness, cv2.LINE_AA)


def draw_detections(
    image_rgb: np.ndarray,
    detections: list[dict],
    color: tuple[int, int, int] = AMBER,
    show_labels: bool = True,
) -> np.ndarray:
    """Draw YOLO-style detections [{'bbox': [x1,y1,x2,y2], 'defect_type', 'confidence'}]."""
    out = image_rgb.copy()
    if not detections:
        return out
    scale = _font_scale(out.shape[:2])
    thickness = max(2, int(round(min(out.shape[:2]) / 300)))
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
        if show_labels:
            label = det.get("defect_type", "defect").replace("_", " ")
            _draw_label(out, f"{label} {float(det.get('confidence', 0.0)):.2f}", x1, y1 - 3, color, scale)
    return out


def combined_overlay(
    image_rgb: np.ndarray,
    heat_norm: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    detections: list[dict] | None = None,
    alpha: float = 0.40,
    heat_alpha: float = 0.38,
) -> np.ndarray:
    """Heatmap + segmentation mask (cyan) + YOLO boxes (amber) on one image."""
    out = image_rgb.copy()
    if heat_norm is not None:
        out = heatmap_overlay(out, heat_norm, alpha=heat_alpha)
    if mask is not None and np.asarray(mask).max() > 0:
        out = mask_overlay(out, mask, color=CYAN, alpha=alpha)
    if detections:
        out = draw_detections(out, detections, color=AMBER)
    return out


def to_heatmap_u8(heat_norm: np.ndarray) -> np.ndarray:
    """Greyscale copy of the normalised heatmap (for optional display)."""
    return np.clip(np.asarray(heat_norm, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
