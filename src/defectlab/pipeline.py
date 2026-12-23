"""Fused inference pipeline used by the API, CLI and figure generation.

Per image and category it combines:
  * unsupervised anomaly detection: PatchCore memory bank + U-Net autoencoder,
    fused in calibration z-score space, producing a pixel anomaly heatmap;
  * supervised defect segmentation: joint U-Net probability map -> binary mask;
  * supervised detection / classification: YOLO11 boxes + defect-type labels.

Decision rule: an image is flagged defective when the fused anomaly score
exceeds its calibrated threshold (99th percentile of held-out normal training
images) OR YOLO reports a detection above the high-confidence threshold.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .config import artifacts_dir, categories as cfg_categories, data_root
from .data.dataset import load_rgb_np
from .imaging import image_to_rgb_np
from .models.autoencoder import AutoencoderDetector
from .models.patchcore import PatchCoreDetector
from .models.segmentation import SegmentationPredictor
from .models.yolo import YoloPredictor
from .training.autoencoder import autoencoder_checkpoint_path
from .training.patchcore import patchcore_checkpoint_path
from .training.segmentation import seg_checkpoint_path
from .training.yolo import yolo_best_path
from .utils import device_label, ensure_dir, get_device, now_iso
from .viz import combined_overlay, draw_detections, heatmap_overlay, mask_overlay

HEAT_DISPLAY_LOG_CAP = 6.0


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-float(x))))


def display_heat_from_norm(norm_map: np.ndarray, cap: float = HEAT_DISPLAY_LOG_CAP) -> np.ndarray:
    """Log-compress a calibration-normalised anomaly map to [0, 1] for display."""
    m = np.clip(np.asarray(norm_map, dtype=np.float32), 0.0, None)
    return np.clip(np.log1p(m) / np.log1p(cap), 0.0, 1.0)


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    m = np.asarray(mask) > 0
    if not m.any():
        return None
    ys, xs = np.where(m)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


class InferencePipeline:
    """Loads every available artifact once and runs the full inspection on an image."""

    def __init__(self, cfg: dict, device: str | torch.device | None = None, verbose: bool = False) -> None:
        self.cfg = cfg
        self.verbose = verbose
        self.categories = cfg_categories(cfg)
        self.device = torch.device(device) if device is not None else get_device(cfg["runtime"]["device"])
        self.errors: list[str] = []
        self.patchcore: dict[str, PatchCoreDetector] = {}
        self.autoencoder: dict[str, AutoencoderDetector] = {}
        self.seg: SegmentationPredictor | None = None
        self.yolo: YoloPredictor | None = None
        self.fusion_w = float(cfg["anomaly"]["fusion"]["patchcore_weight"])
        self.det_conf = float(cfg["inference"]["detection_conf"])
        self.det_high_conf = float(cfg["inference"]["detection_high_conf"])
        self.seg_threshold = float(cfg["inference"]["seg_threshold"])
        self.heatmap_alpha = float(cfg["inference"]["heatmap_alpha"])
        self._load()

    # ------------------------------- loading -------------------------------- #
    def _load(self) -> None:
        for cat in self.categories:
            pc_path = patchcore_checkpoint_path(self.cfg, cat)
            if pc_path.exists():
                try:
                    self.patchcore[cat] = PatchCoreDetector.load(pc_path, device=self.device)
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"patchcore[{cat}]: {exc}")
            ae_path = autoencoder_checkpoint_path(self.cfg, cat)
            if ae_path.exists():
                try:
                    self.autoencoder[cat] = AutoencoderDetector.load(ae_path, device=self.device)
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"autoencoder[{cat}]: {exc}")
        seg_path = seg_checkpoint_path(self.cfg)
        if seg_path.exists():
            try:
                self.seg = SegmentationPredictor(seg_path, device=self.device)
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"segmentation: {exc}")
        yolo_path = yolo_best_path(self.cfg)
        if yolo_path.exists():
            try:
                self.yolo = YoloPredictor(
                    yolo_path,
                    device=self.device,
                    conf=self.det_conf,
                    iou=float(self.cfg["detection"]["iou"]),
                    imgsz=int(self.cfg["detection"]["imgsz"]),
                )
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"detection: {exc}")
        if self.verbose:
            print(f"[pipeline] device={device_label(self.device)} | patchcore={sorted(self.patchcore)} | "
                  f"autoencoder={sorted(self.autoencoder)} | unet={self.seg is not None} | yolo={self.yolo is not None}")

    def reload(self) -> None:
        self.errors.clear()
        self.patchcore.clear()
        self.autoencoder.clear()
        self.seg = None
        self.yolo = None
        self._load()

    # ------------------------------ description ----------------------------- #
    def describe(self) -> dict:
        pc_details = {
            cat: {
                "bank_size": int(m.fit_info.get("bank_size", 0)),
                "threshold": float(m.calibration.get("threshold", 0.0)),
                "threshold_z": m.threshold_z(),
                "backbone": m.backbone_name,
                "image_size": m.image_size,
            }
            for cat, m in self.patchcore.items()
        }
        ae_details = {
            cat: {
                "threshold": float(m.calibration.get("threshold", 0.0)),
                "threshold_z": m.threshold_z(),
                "num_parameters": m.num_parameters,
                "image_size": m.image_size,
            }
            for cat, m in self.autoencoder.items()
        }
        models = {
            "patchcore": {"available": bool(self.patchcore), "categories": sorted(self.patchcore), "details": pc_details},
            "unet_autoencoder": {"available": bool(self.autoencoder), "categories": sorted(self.autoencoder), "details": ae_details},
            "unet_segmentation": {
                "available": self.seg is not None,
                "categories": list(self.categories) if self.seg is not None else [],
                "details": {"num_parameters": self.seg.num_parameters, "image_size": self.seg.image_size} if self.seg else {},
            },
            "yolo": {
                "available": self.yolo is not None,
                "categories": list(self.categories) if self.yolo is not None else [],
                "details": {"weights": Path(self.yolo.weights_path).name if self.yolo else None,
                            "num_classes": len(self.yolo.names) if self.yolo else 0,
                            "imgsz": self.yolo.imgsz if self.yolo else None},
            },
        }
        return {
            "device": device_label(self.device),
            "device_type": self.device.type,
            "fusion_patchcore_weight": self.fusion_w,
            "models": models,
            "errors": list(self.errors),
            "ready": any(m["available"] for m in models.values()),
        }

    def has_models_for(self, cat: str) -> bool:
        return cat in self.patchcore or cat in self.autoencoder

    # -------------------------------- predict ------------------------------- #
    def predict(
        self,
        image: Any,
        category: str,
        filename: str = "image.png",
        ground_truth: dict | None = None,
        run_id: str | None = None,
        save: bool = True,
        overlay_dir: str | Path | None = None,
        written: bool = False,
    ) -> dict:
        """Run all models on one image and return a JSON-serialisable inspection report.

        ``written`` means ``image`` already is an RGB uint8 numpy array (skip re-encoding).
        """
        if category not in self.categories:
            raise ValueError(f"Unknown category '{category}'. Configured: {self.categories}")
        t_start = time.perf_counter()
        img = image if written else image_to_rgb_np(image)
        h, w = img.shape[:2]
        lat: dict[str, float] = {}

        # ---- unsupervised anomaly models ----
        pc = self.patchcore.get(category)
        ae = self.autoencoder.get(category)
        pc_info: dict | None = None
        ae_info: dict | None = None
        norm_pc: np.ndarray | None = None
        norm_ae: np.ndarray | None = None
        if pc is not None:
            t = time.perf_counter()
            score_pc, map_pc = pc.predict(img, smooth=True)
            lat["patchcore"] = (time.perf_counter() - t) * 1000.0
            z_pc, thr_z = pc.zscore(score_pc), pc.threshold_z()
            pc_info = {
                "score": float(score_pc),
                "z": z_pc,
                "threshold": float(pc.calibration.get("threshold", 0.0)),
                "threshold_z": thr_z,
                "is_anomalous": bool(z_pc >= thr_z),
            }
            norm_pc = map_pc / float(pc.calibration.get("map_norm", 1.0) or 1.0)
        if ae is not None:
            t = time.perf_counter()
            score_ae, map_ae = ae.predict(img, smooth=True)
            lat["autoencoder"] = (time.perf_counter() - t) * 1000.0
            z_ae, thr_z_ae = ae.zscore(score_ae), ae.threshold_z()
            ae_info = {
                "score": float(score_ae),
                "z": z_ae,
                "threshold": float(ae.calibration.get("threshold", 0.0)),
                "threshold_z": thr_z_ae,
                "is_anomalous": bool(z_ae >= thr_z_ae),
            }
            norm_ae = map_ae / float(ae.calibration.get("map_norm", 1.0) or 1.0)

        t = time.perf_counter()
        has_anomaly_model = pc is not None or ae is not None
        if pc is not None and ae is not None:
            w_pc = self.fusion_w
            fused_z = w_pc * pc_info["z"] + (1.0 - w_pc) * ae_info["z"]
            fused_thr = w_pc * pc_info["threshold_z"] + (1.0 - w_pc) * ae_info["threshold_z"]
            norm_map = w_pc * norm_pc + (1.0 - w_pc) * norm_ae
        elif pc is not None:
            w_pc = 1.0
            fused_z, fused_thr, norm_map = pc_info["z"], pc_info["threshold_z"], norm_pc
        elif ae is not None:
            w_pc = 0.0
            fused_z, fused_thr, norm_map = ae_info["z"], ae_info["threshold_z"], norm_ae
        else:
            w_pc = 0.0
            fused_z, fused_thr, norm_map = 0.0, 0.0, None
        anomaly_flag = bool(has_anomaly_model and fused_z >= fused_thr)
        anomaly_conf = _sigmoid(1.5 * (fused_z - fused_thr)) if has_anomaly_model else 0.0
        display_pct = 0.0
        if has_anomaly_model and fused_thr > 0:
            display_pct = float(np.clip(100.0 * fused_z / (2.0 * fused_thr), 0.0, 100.0))
        anomaly = {
            "available": has_anomaly_model,
            "score": float(fused_z),
            "threshold": float(fused_thr),
            "is_anomalous": anomaly_flag,
            "ratio": float(fused_z / fused_thr) if fused_thr > 0 else None,
            "display_score": round(display_pct, 1),
            "confidence": float(anomaly_conf),
            "method": "z-score fusion (PatchCore + U-Net autoencoder)" if (pc is not None and ae is not None) else (
                "PatchCore z-score" if pc is not None else ("U-Net autoencoder z-score" if ae is not None else "unavailable")
            ),
            "models": {"patchcore": pc_info, "unet_autoencoder": ae_info},
            "weights": {"patchcore": w_pc, "unet_autoencoder": 1.0 - w_pc},
            "threshold_basis": "99th percentile of held-out normal training images (per category)",
        }
        lat["fusion"] = (time.perf_counter() - t) * 1000.0

        # ---- supervised segmentation ----
        seg_mask: np.ndarray | None = None
        prob: np.ndarray | None = None
        segmentation: dict = {"available": False, "area_px": 0, "area_ratio": 0.0, "bbox": None}
        if self.seg is not None:
            t = time.perf_counter()
            prob, seg_mask = self.seg.predict(img, threshold=self.seg_threshold)
            lat["segmentation"] = (time.perf_counter() - t) * 1000.0
            segmentation = {
                "available": True,
                "area_px": int(seg_mask.sum()),
                "area_ratio": float(seg_mask.mean()),
                "bbox": mask_bbox(seg_mask),
                "threshold": self.seg_threshold,
            }
            if norm_map is not None and seg_mask.any():
                # does the U-Net mask overlap the strongest anomaly region?
                heat_bin = display_heat_from_norm(norm_map) >= 0.35
                segmentation["overlaps_anomaly"] = bool((seg_mask & heat_bin).sum() > 0)

        # ---- supervised detection / classification ----
        detections: list[dict] = []
        if self.yolo is not None:
            t = time.perf_counter()
            raw_dets = self.yolo.predict(img, conf=self.det_conf)
            lat["detection"] = (time.perf_counter() - t) * 1000.0
            detections = [
                {
                    "defect_type": d["defect_type"],
                    "category": d["category"],
                    "class_name": d["class_name"],
                    "confidence": float(d["confidence"]),
                    "bbox": [round(float(v), 2) for v in d["bbox"]],
                }
                for d in raw_dets
            ]
        det_flag = any(d["confidence"] >= self.det_high_conf for d in detections)
        top_det = detections[0] if detections else None

        # ---- fused decision ----
        verdict = "defect" if (anomaly_flag or det_flag) else "ok"
        if det_flag and top_det is not None:
            classification = {
                "label": top_det["defect_type"],
                "defect_type": top_det["defect_type"],
                "category": top_det["category"],
                "confidence": float(top_det["confidence"]),
                "source": "yolo",
            }
        elif anomaly_flag:
            classification = {
                "label": "unidentified anomaly",
                "defect_type": None,
                "category": None,
                "confidence": float(anomaly_conf),
                "source": "anomaly",
            }
        else:
            classification = {
                "label": "good",
                "defect_type": None,
                "category": None,
                "confidence": float(1.0 - anomaly_conf) if has_anomaly_model else 1.0,
                "source": "verdict",
            }
        confidence = max(float(anomaly_conf) if anomaly_flag else 0.0, float(top_det["confidence"]) if det_flag and top_det else 0.0)
        if verdict == "ok":
            confidence = float(1.0 - anomaly_conf) if has_anomaly_model else 0.0
        signals = {
            "anomaly": anomaly_flag,
            "detection": det_flag,
            "segmentation_area_ratio": segmentation.get("area_ratio", 0.0),
        }
        if anomaly_flag and det_flag:
            agreement = "anomaly + yolo agree"
        elif anomaly_flag:
            agreement = "anomaly only"
        elif det_flag:
            agreement = "yolo only"
        else:
            agreement = "both normal"

        # ---- overlays ----
        rid = run_id or new_run_id()
        overlays: dict[str, str | None] = {"original": None, "heatmap": None, "segmentation": None, "detection": None, "combined": None}
        if save:
            out_dir = ensure_dir(Path(overlay_dir) if overlay_dir is not None else artifacts_dir(self.cfg) / "inference")
            heat_u8 = None
            if norm_map is not None:
                heat_u8 = display_heat_from_norm(norm_map)
                cv2.imwrite(str(out_dir / f"{rid}_heatmap.png"), cv2.cvtColor(heatmap_overlay(img, heat_u8, alpha=self.heatmap_alpha), cv2.COLOR_RGB2BGR))
            if seg_mask is not None:
                cv2.imwrite(str(out_dir / f"{rid}_segmentation.png"), cv2.cvtColor(mask_overlay(img, seg_mask), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_dir / f"{rid}_detection.png"), cv2.cvtColor(draw_detections(img, detections), cv2.COLOR_RGB2BGR))
            combined = combined_overlay(img, heat_u8, seg_mask, detections, alpha=0.28, heat_alpha=self.heatmap_alpha)
            cv2.imwrite(str(out_dir / f"{rid}_combined.png"), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_dir / f"{rid}_original.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            overlays = {
                "original": f"/media/inference/{rid}_original.png",
                "heatmap": f"/media/inference/{rid}_heatmap.png" if heat_u8 is not None else None,
                "segmentation": f"/media/inference/{rid}_segmentation.png" if seg_mask is not None else None,
                "detection": f"/media/inference/{rid}_detection.png",
                "combined": f"/media/inference/{rid}_combined.png",
            }

        # ---- optional ground truth comparison (demo samples from the test set) ----
        gt_out: dict | None = None
        if ground_truth:
            is_good = bool(ground_truth.get("is_good", False))
            gt_defect = ground_truth.get("defect_type", "good")
            expected = "ok" if is_good else "defect"
            verdict_correct = verdict == expected
            if is_good:
                classification_correct = verdict == "ok"
            else:
                classification_correct = classification["defect_type"] == gt_defect
            gt_out = {
                "defect_type": gt_defect,
                "is_good": is_good,
                "expected_verdict": expected,
                "verdict_correct": bool(verdict_correct),
                "classification_correct": bool(classification_correct),
                "mask_url": ground_truth.get("mask_url"),
                "source": ground_truth.get("source", "MVTec AD test set"),
            }

        lat["postprocess"] = (time.perf_counter() - t_start) * 1000.0 - sum(lat.values())
        lat["total"] = (time.perf_counter() - t_start) * 1000.0
        lat = {k: round(v, 1) for k, v in lat.items()}

        return {
            "id": rid,
            "created_at": now_iso(),
            "filename": filename,
            "category": category,
            "image_size": [int(w), int(h)],
            "verdict": verdict,
            "agreement": agreement,
            "confidence": round(float(confidence), 4),
            "classification": classification,
            "anomaly": anomaly,
            "segmentation": segmentation,
            "detections": detections,
            "signals": signals,
            "latency_ms": lat,
            "overlays": overlays,
            "ground_truth": gt_out,
        }
