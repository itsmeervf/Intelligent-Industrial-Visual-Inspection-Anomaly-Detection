"""YOLO11 predictor wrapper (Ultralytics) for supervised defect detection / classification."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


class YoloPredictor:
    """Wraps an Ultralytics YOLO checkpoint and returns plain dict detections."""

    def __init__(
        self,
        weights_path: str | Path,
        device: torch.device | str = "cpu",
        conf: float = 0.25,
        iou: float = 0.6,
        imgsz: int = 512,
    ) -> None:
        from ultralytics import YOLO

        self.weights_path = str(weights_path)
        self.model = YOLO(self.weights_path)
        self.names: dict[int, str] = {int(k): str(v) for k, v in self.model.names.items()}
        dev = torch.device(device)
        self.device_arg: int | str = 0 if dev.type == "cuda" else "cpu"
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)

    def _parse(self, result) -> list[dict]:
        dets: list[dict] = []
        boxes = getattr(result, "boxes", None)
        conf_t = getattr(boxes, "conf", None)
        if boxes is None or conf_t is None or len(conf_t) == 0:
            return dets
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            name = self.names.get(int(k), str(k))
            if "__" in name:
                cat, defect = name.split("__", 1)
            else:
                cat, defect = "", name
            dets.append(
                {
                    "class_name": name,
                    "category": cat,
                    "defect_type": defect,
                    "confidence": float(c),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                }
            )
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        return dets

    def predict(self, image_rgb: np.ndarray, conf: float | None = None) -> list[dict]:
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res = self.model.predict(
            bgr,
            conf=float(self.conf if conf is None else conf),
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device_arg,
            verbose=False,
        )[0]
        return self._parse(res)

    def predict_batch(self, images_rgb: list[np.ndarray], conf: float | None = None, chunk: int = 8) -> list[list[dict]]:
        out: list[list[dict]] = []
        for i in range(0, len(images_rgb), chunk):
            batch = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in images_rgb[i : i + chunk]]
            results = self.model.predict(
                batch,
                conf=float(self.conf if conf is None else conf),
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device_arg,
                verbose=False,
            )
            out.extend(self._parse(r) for r in results)
        return out
