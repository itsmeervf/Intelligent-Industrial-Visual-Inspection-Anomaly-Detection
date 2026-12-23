"""Export the supervised split to YOLO format and train the YOLO11 detector."""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from ..config import artifacts_dir, categories as cfg_categories, data_root
from ..data.dataset import load_mask_np
from ..data.index import class_names, load_splits
from ..imaging import mask_to_boxes
from ..utils import ensure_dir, load_json, now_iso, save_json, seed_everything


def yolo_dataset_dir(cfg: dict) -> Path:
    return artifacts_dir(cfg) / "yolo_dataset"


def yolo_best_path(cfg: dict) -> Path:
    return artifacts_dir(cfg) / "detection" / "yolo_best.pt"


def _label_lines(boxes: list[list[int]], cls_idx: int, width: int, height: int) -> list[str]:
    lines = []
    for x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2.0 / width
        cy = (y1 + y2) / 2.0 / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
        bw, bh = min(max(bw, 1e-4), 1.0), min(max(bh, 1e-4), 1.0)
        lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _force_remove(path: Path, attempts: int = 6) -> None:
    """Remove a directory tree even when OneDrive leaves files read-only or briefly locked."""
    import os
    import stat
    import time

    def on_error(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass

    for i in range(attempts):
        try:
            shutil.rmtree(path, onexc=on_error)
            return
        except FileNotFoundError:
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(1.0 + i)


def export_yolo_dataset(cfg: dict, force: bool = True) -> Path:
    """Write images/labels for train/val into ``artifacts/yolo_dataset`` + ``data.yaml``."""
    split = load_splits(cfg)
    names = class_names(cfg)
    name_to_idx = {n: i for i, n in enumerate(names)}
    root = data_root(cfg)
    out = yolo_dataset_dir(cfg)
    if force and out.exists():
        _force_remove(out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        ensure_dir(out / sub)
    min_area = int(cfg["detection"]["min_component_area"])
    stats = {"train": {"images": 0, "boxes": 0, "good": 0}, "val": {"images": 0, "boxes": 0, "good": 0}}

    for cat in cfg_categories(cfg):
        c = split["categories"][cat]
        for split_name, parts in (("train", ("train", "good_train")), ("val", ("val", "good_val"))):
            for part in parts:
                for item in c[part]:
                    src = root / item["image"]
                    defect = item["defect"]
                    stem = f"{cat}_{defect}_{Path(item['image']).stem}"
                    dest_img = out / "images" / split_name / f"{stem}{src.suffix.lower()}"
                    shutil.copy2(src, dest_img)
                    lines: list[str] = []
                    if item.get("mask"):
                        mask = load_mask_np(root / item["mask"])
                        h, w = mask.shape[:2]
                        boxes = mask_to_boxes(mask, min_area=min_area, expand=2)
                        lines = _label_lines(boxes, name_to_idx[f"{cat}__{defect}"], w, h)
                        stats[split_name]["boxes"] += len(boxes)
                    else:
                        stats[split_name]["good"] += 1
                    label_path = out / "labels" / split_name / f"{stem}.txt"
                    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    stats[split_name]["images"] += 1

    data = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(names)},
    }
    yaml_path = out / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    save_json(out / "export_stats.json", {"created_at": now_iso(), "classes": names, "stats": stats})
    print(f"[yolo-export] {stats['train']['images']} train images ({stats['train']['boxes']} boxes) | "
          f"{stats['val']['images']} val images ({stats['val']['boxes']} boxes) | {len(names)} classes -> {out}")
    return out


def train_yolo(cfg: dict, device, epochs: int | None = None, imgsz: int | None = None, batch: int | None = None, resume: bool = False) -> dict:
    """Train YOLO11 on the exported dataset; copy best.pt to artifacts/detection/yolo_best.pt."""
    from ultralytics import YOLO

    dc = cfg["detection"]
    seed_everything(int(cfg["seed"]))
    data_dir = export_yolo_dataset(cfg)
    data_yaml = data_dir / "data.yaml"
    epochs = int(epochs if epochs is not None else dc["epochs"])
    imgsz = int(imgsz if imgsz is not None else dc["imgsz"])
    batch = int(batch if batch is not None else dc["batch"])
    project = ensure_dir(artifacts_dir(cfg) / "detection")
    device_arg: int | str = 0 if str(device).startswith("cuda") else "cpu"

    run_dir = project / "yolo"
    last_weights = run_dir / "weights" / "last.pt"
    if resume and last_weights.exists():
        print(f"[yolo] resuming Ultralytics run from {last_weights}")
        model = YOLO(str(last_weights))
        model.train(resume=True)
    else:
        model = YOLO(str(dc["model"]))
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device_arg,
            workers=int(dc["workers"]),
            project=str(project),
            name="yolo",
            exist_ok=True,
            seed=int(cfg["seed"]),
            deterministic=True,
            patience=int(dc["patience"]),
            cos_lr=True,
            plots=True,
            verbose=True,
        )
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        best = run_dir / "weights" / "last.pt"
    dest = yolo_best_path(cfg)
    shutil.copy2(best, dest)
    # keep the run's results table next to the logs for reporting
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        shutil.copy2(results_csv, artifacts_dir(cfg) / "logs" / "yolo_results.csv")
    summary = load_json(artifacts_dir(cfg) / "logs" / "yolo_train_summary.json", default={}) or {}
    summary.update({"weights": str(dest), "epochs": epochs, "imgsz": imgsz, "batch": batch, "trained_at": now_iso()})
    save_json(artifacts_dir(cfg) / "logs" / "yolo_train_summary.json", summary)
    print(f"[yolo] best weights -> {dest}")
    return {"weights": str(dest), "run_dir": str(run_dir), "epochs": epochs}
