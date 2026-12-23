"""API tests using FastAPI's TestClient against the tiny synthetic dataset (no trained models)."""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defectlab.api.main import create_app
from defectlab.api.store import InspectionStore

CATEGORY = "widget"


def _png_bytes(size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 130, 140)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tiny_cfg):
    app = create_app(tiny_cfg, load_pipeline=False)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["pipeline_loaded"] is False
    assert body["ready"] is False
    assert body["benchmark_available"] is False


def test_categories_and_samples(client):
    r = client.get("/api/categories")
    assert r.status_code == 200
    body = r.json()
    assert len(body["categories"]) == 1
    cat = body["categories"][0]
    assert cat["name"] == CATEGORY
    assert cat["train_good"] == 14 and cat["test_good"] == 4 and cat["test_defect"] == 12
    assert {d["name"] for d in cat["defect_types"]} == {"crack", "stain"}
    assert all(v is False for v in cat["models"].values())

    r = client.get("/api/samples", params={"category": CATEGORY, "limit": 10})
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert len(samples) == 10
    assert any(s["is_good"] for s in samples) and any(not s["is_good"] for s in samples)
    defect_sample = next(s for s in samples if not s["is_good"])
    assert defect_sample["mask_url"] is not None
    r = client.get(defect_sample["image_url"])
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/")
    r = client.get(defect_sample["mask_url"])
    assert r.status_code == 200

    assert client.get("/api/samples", params={"category": "nope"}).status_code == 404
    assert client.get("/api/samples/unknown/test/crack/000.png").status_code == 404
    assert client.get(f"/api/samples/{CATEGORY}/test/crack/nope.png").status_code == 404
    assert client.get(f"/api/samples/{CATEGORY}/test/crack/bad%20name.png").status_code == 400
    assert client.get(f"/api/samples/{CATEGORY}/test/..%2F..%2Fx/000.png").status_code in (400, 404)


def test_benchmark_missing_returns_404(client):
    r = client.get("/api/benchmark")
    assert r.status_code == 404
    r = client.get("/api/models")
    assert r.status_code == 200
    assert r.json()["benchmark"] is None and r.json()["runtime"] is None


def test_predict_without_models_returns_503(client):
    files = {"file": ("x.png", _png_bytes(), "image/png")}
    r = client.post("/api/predict", files=files, data={"category": CATEGORY})
    assert r.status_code == 503
    r = client.post("/api/predict/sample", json={"category": CATEGORY, "defect": "crack", "filename": "000.png"})
    assert r.status_code == 503
    # bad inputs are rejected before touching the pipeline
    r = client.post("/api/predict", files=files, data={"category": "unknown"})
    assert r.status_code == 400
    r = client.post("/api/predict", files={"file": ("x.png", b"not an image", "image/png")}, data={"category": CATEGORY})
    assert r.status_code == 400
    r = client.post("/api/predict", files={"file": ("x.png", b"", "image/png")}, data={"category": CATEGORY})
    assert r.status_code == 400


def _payload(rid: str, verdict: str = "defect", defect_type: str | None = "crack") -> dict:
    return {
        "id": rid,
        "created_at": "2026-01-01T00:00:00+00:00",
        "filename": "sample.png",
        "category": CATEGORY,
        "verdict": verdict,
        "agreement": "anomaly + yolo agree" if verdict == "defect" else "both normal",
        "confidence": 0.91,
        "classification": {"label": defect_type or "good", "defect_type": defect_type, "confidence": 0.91},
        "anomaly": {"score": 4.2, "threshold": 3.0},
        "latency_ms": {"total": 123.4},
    }


def test_history_store_and_routes(client, tiny_cfg):
    store = InspectionStore(f"{tiny_cfg['runtime']['artifacts_dir']}/defectlab.db")
    store.add(_payload("run-1", "defect", "crack"))
    store.add(_payload("run-2", "ok", None))
    assert store.get("run-1")["verdict"] == "defect"
    assert store.get("missing") is None

    r = client.get("/api/history")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    assert {it["id"] for it in body["items"]} == {"run-1", "run-2"}
    assert body["stats"]["total"] == 2 and body["stats"]["defect"] == 1 and body["stats"]["ok"] == 1
    assert body["items"][0]["thumbnail_url"].startswith("/media/inference/")

    r = client.get("/api/history/run-1")
    assert r.status_code == 200 and r.json()["anomaly"]["score"] == 4.2
    assert client.get("/api/history/nope").status_code == 404

    r = client.delete("/api/history/run-1")
    assert r.status_code == 200 and r.json() == {"deleted": "run-1"}
    assert client.delete("/api/history/run-1").status_code == 404

    r = client.delete("/api/history")
    assert r.status_code == 200 and r.json()["deleted"] == 1
    assert client.get("/api/history").json()["total"] == 0
