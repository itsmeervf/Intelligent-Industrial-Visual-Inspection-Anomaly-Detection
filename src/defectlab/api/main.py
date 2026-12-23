"""FastAPI application: inference, benchmark data, sample gallery, history and static UI."""
from __future__ import annotations

import io
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .. import __version__
from ..config import artifacts_dir, categories as cfg_categories, data_root, load_config, results_dir, ROOT
from ..data.download import verify_dataset
from ..data.index import defect_types, list_test
from ..pipeline import InferencePipeline
from ..utils import ensure_dir, load_json, now_iso

MAX_UPLOAD_BYTES = 30 * 1024 * 1024
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")
_SAFE_DEFECT = re.compile(r"^[A-Za-z0-9_\-]+$")

FIGURE_CAPTIONS = {
    "auroc_comparison.png": "Unsupervised anomaly detection: image AUROC, pixel AUROC and AUPRO per category",
    "anomaly_distributions.png": "Fused anomaly score distributions (normal vs defective test images) with calibrated thresholds",
    "supervised_scores.png": "Supervised U-Net segmentation (Dice) and YOLO11 detection/classification on the held-out split",
    "training_curves.png": "Training dynamics of the U-Net autoencoder and the supervised U-Net",
    "qualitative_grid.png": "Qualitative results: input, ground truth, fused anomaly map, U-Net segmentation, YOLO detections",
}


class SampleRequest(BaseModel):
    category: str
    defect: str
    filename: str = Field(min_length=1)


def _build_sample_list(cfg: dict, cat: str, limit: int = 24) -> list[dict]:
    items = list_test(cfg, cat)
    defects = sorted([it for it in items if not it["is_good"]], key=lambda it: (it["defect"], it["image"].name))
    goods = [it for it in items if it["is_good"]]
    n_good = max(2, min(len(goods), limit // 4))
    n_def = max(1, limit - n_good)
    chosen: list[dict] = []
    if defects:
        idxs = np.linspace(0, len(defects) - 1, num=min(n_def, len(defects))).round().astype(int)
        seen = set()
        for i in idxs:
            if int(i) not in seen:
                seen.add(int(i))
                chosen.append(defects[int(i)])
    if goods:
        idxs = np.linspace(0, len(goods) - 1, num=min(n_good, len(goods))).round().astype(int)
        seen = set()
        for i in idxs:
            if int(i) not in seen:
                seen.add(int(i))
                chosen.append(goods[int(i)])
    out = []
    order = {"defect": 0, "good": 1}
    chosen.sort(key=lambda it: (order["good" if it["is_good"] else "defect"], it["defect"], it["image"].name))
    for it in chosen:
        defect = it["defect"]
        name = it["image"].name
        mask_name = it["mask"].name if it["mask"] is not None else None
        out.append(
            {
                "id": f"{cat}/{defect}/{name}",
                "category": cat,
                "defect_type": defect,
                "is_good": bool(it["is_good"]),
                "filename": name,
                "image_url": f"/api/samples/{cat}/test/{defect}/{name}",
                "mask_url": f"/api/samples/{cat}/mask/{defect}/{mask_name}" if mask_name else None,
            }
        )
    return out


def create_app(cfg: dict | None = None, load_pipeline: bool = True) -> FastAPI:
    cfg = cfg or load_config(os.environ.get("DEFECTLAB_CONFIG"))
    if os.environ.get("DEFECTLAB_DEVICE"):
        cfg["runtime"]["device"] = os.environ["DEFECTLAB_DEVICE"]
    cats = cfg_categories(cfg)
    art = ensure_dir(artifacts_dir(cfg))
    inference_dir = ensure_dir(art / "inference")
    res_dir = ensure_dir(results_dir(cfg))
    figures_dir = ensure_dir(res_dir / "figures")
    state: dict = {"pipeline": None, "store": None, "lock": threading.Lock(), "load_error": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from .store import InspectionStore

        state["store"] = InspectionStore(art / "defectlab.db")
        if load_pipeline:
            try:
                state["pipeline"] = InferencePipeline(cfg, verbose=False)
            except Exception as exc:  # noqa: BLE001
                state["load_error"] = f"{type(exc).__name__}: {exc}"
        yield
        state["pipeline"] = None

    app = FastAPI(title="DefectLab API", version=__version__, description="Industrial defect detection with deep learning on MVTec AD", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
    app.state.cfg = cfg
    app.state.state = state

    # --------------------------- static file mounts -------------------------- #
    app.mount("/media/inference", StaticFiles(directory=str(inference_dir)), name="inference")
    app.mount("/media/figures", StaticFiles(directory=str(figures_dir)), name="figures")

    # --------------------------------- helpers ------------------------------- #
    def get_pipeline() -> InferencePipeline:
        pipe = state.get("pipeline")
        if pipe is None:
            detail = "Models are not loaded. Train artifacts first (defectlab train-anomaly && defectlab train-unet && defectlab train-yolo)."
            if state.get("load_error"):
                detail += f" Loader error: {state['load_error']}"
            raise HTTPException(status_code=503, detail=detail)
        return pipe

    def get_store():
        if state.get("store") is None:
            from .store import InspectionStore

            state["store"] = InspectionStore(art / "defectlab.db")
        return state["store"]

    def read_benchmark() -> dict | None:
        return load_json(res_dir / "metrics.json")

    # ---------------------------------- routes ------------------------------- #
    @app.get("/api/health")
    def health() -> dict:
        pipe = state.get("pipeline")
        desc = pipe.describe() if pipe is not None else None
        return {
            "status": "ok",
            "version": __version__,
            "time": now_iso(),
            "pipeline_loaded": pipe is not None,
            "load_error": state.get("load_error"),
            "device": desc["device"] if desc else None,
            "device_type": desc["device_type"] if desc else None,
            "ready": bool(desc["ready"]) if desc else False,
            "models": {k: {"available": v["available"], "categories": len(v["categories"])} for k, v in desc["models"].items()} if desc else {},
            "benchmark_available": (res_dir / "metrics.json").exists(),
        }

    @app.get("/api/categories")
    def list_categories() -> dict:
        pipe = state.get("pipeline")
        status = verify_dataset(cfg, cats)
        out = []
        for cat in cats:
            info = status["categories"].get(cat, {})
            defects = info.get("defects", {})
            defect_list = [{"name": d, "count": v.get("images", 0)} for d, v in defects.items()]
            out.append(
                {
                    "name": cat,
                    "train_good": info.get("train_good", 0),
                    "test_good": info.get("test_good", 0),
                    "test_defect": sum(v.get("images", 0) for v in defects.values()),
                    "defect_types": defect_list,
                    "models": {
                        "patchcore": bool(pipe and cat in pipe.patchcore),
                        "unet_autoencoder": bool(pipe and cat in pipe.autoencoder),
                        "unet_segmentation": bool(pipe and pipe.seg is not None),
                        "yolo": bool(pipe and pipe.yolo is not None),
                    },
                }
            )
        return {"categories": out, "fusion_weight_patchcore": float(cfg["anomaly"]["fusion"]["patchcore_weight"])}

    @app.get("/api/models")
    def models_info() -> dict:
        pipe = state.get("pipeline")
        bench = read_benchmark() or {}
        return {
            "runtime": pipe.describe() if pipe is not None else None,
            "load_error": state.get("load_error"),
            "benchmark": {
                "generated_at": bench.get("generated_at"),
                "unsupervised_macro": bench.get("unsupervised", {}).get("macro"),
                "segmentation_overall": bench.get("supervised", {}).get("segmentation", {}).get("overall"),
                "detection_overall": bench.get("supervised", {}).get("detection", {}).get("overall"),
                "models": bench.get("models"),
                "protocols": bench.get("protocols"),
                "system": bench.get("system"),
                "dataset": bench.get("dataset"),
            }
            if bench
            else None,
        }

    @app.get("/api/benchmark")
    def benchmark() -> dict:
        bench = read_benchmark()
        if not bench:
            raise HTTPException(status_code=404, detail="No benchmark yet. Run: python -m defectlab evaluate")
        figures = []
        for name, caption in FIGURE_CAPTIONS.items():
            if (figures_dir / name).exists():
                figures.append({"name": name, "url": f"/media/figures/{name}", "caption": caption})
        bench = dict(bench)
        bench["figures"] = figures
        return bench

    @app.get("/api/samples")
    def samples(category: str = Query(...), limit: int = Query(24, ge=4, le=60)) -> dict:
        if category not in cats:
            raise HTTPException(status_code=404, detail=f"Unknown category '{category}'")
        return {"category": category, "samples": _build_sample_list(cfg, category, limit=limit)}

    def _safe_rel(category: str, defect: str, filename: str) -> None:
        if category not in cats:
            raise HTTPException(status_code=404, detail="Unknown category")
        if not _SAFE_DEFECT.match(defect) or not _SAFE_NAME.match(filename):
            raise HTTPException(status_code=400, detail="Invalid path component")

    @app.get("/api/samples/{category}/test/{defect}/{filename}")
    def sample_image(category: str, defect: str, filename: str) -> FileResponse:
        _safe_rel(category, defect, filename)
        path = data_root(cfg) / category / "test" / defect / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Sample image not found")
        return FileResponse(path)

    @app.get("/api/samples/{category}/mask/{defect}/{filename}")
    def sample_mask(category: str, defect: str, filename: str) -> FileResponse:
        _safe_rel(category, defect, filename)
        path = data_root(cfg) / category / "ground_truth" / defect / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Mask not found")
        return FileResponse(path)

    def _run_and_store(image, category: str, filename: str, ground_truth: dict | None = None) -> dict:
        pipe = get_pipeline()
        with state["lock"]:
            try:
                result = pipe.predict(image, category=category, filename=filename, ground_truth=ground_truth)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            get_store().add(result)
        return result

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...), category: str = Form(...)) -> dict:
        if category not in cats:
            raise HTTPException(status_code=400, detail=f"Unknown category '{category}'. Choose one of: {', '.join(cats)}")
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file")
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large (max 30 MB)")
        try:
            img = Image.open(io.BytesIO(contents))
            img.load()
            img = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"Unsupported or corrupt image: {exc}") from exc
        filename = (file.filename or "upload.png").replace("\\", "/").split("/")[-1][:120] or "upload.png"
        return _run_and_store(img, category, filename)

    @app.post("/api/predict/sample")
    def predict_sample(req: SampleRequest) -> dict:
        _safe_rel(req.category, req.defect, req.filename)
        path = data_root(cfg) / req.category / "test" / req.defect / req.filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Sample not found")
        is_good = req.defect == "good"
        gt = {
            "defect_type": req.defect,
            "is_good": is_good,
            "mask_url": None,
            "source": "MVTec AD test set",
        }
        if not is_good:
            mask_path = data_root(cfg) / req.category / "ground_truth" / req.defect / f"{path.stem}_mask.png"
            if mask_path.is_file():
                gt["mask_url"] = f"/api/samples/{req.category}/mask/{req.defect}/{mask_path.name}"
        from PIL import Image as PILImage

        img = PILImage.open(path).convert("RGB")
        result = _run_and_store(img, req.category, req.filename, ground_truth=gt)
        result["sample"] = {"defect": req.defect, "filename": req.filename}
        return result

    @app.get("/api/history")
    def history(limit: int = Query(30, ge=1, le=200), offset: int = Query(0, ge=0)) -> dict:
        store = get_store()
        return {"items": store.list(limit=limit, offset=offset)["items"], "total": store.list(limit=1, offset=0)["total"], "stats": store.stats()}

    @app.get("/api/history/{inspection_id}")
    def history_item(inspection_id: str) -> dict:
        item = get_store().get(inspection_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Inspection not found")
        return item

    @app.delete("/api/history/{inspection_id}")
    def history_delete(inspection_id: str) -> dict:
        ok = get_store().delete(inspection_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Inspection not found")
        return {"deleted": inspection_id}

    @app.delete("/api/history")
    def history_clear() -> dict:
        return {"deleted": get_store().clear()}

    # ------------------------- frontend (optional build) ---------------------- #
    dist = ROOT / "frontend" / "dist"
    if (dist / "index.html").exists():
        assets = dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith("api/") or full_path.startswith("media/"):
                return JSONResponse({"detail": "Not found"}, status_code=404)
            candidate = (dist / full_path).resolve()
            if full_path and candidate.is_file() and str(candidate).startswith(str(dist.resolve())):
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app


app = create_app()
