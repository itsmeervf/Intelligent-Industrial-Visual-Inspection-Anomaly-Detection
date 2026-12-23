"""SQLite persistence for inspection history."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ..utils import now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT,
    category TEXT,
    verdict TEXT,
    agreement TEXT,
    defect_type TEXT,
    confidence REAL,
    anomaly_score REAL,
    anomaly_threshold REAL,
    latency_ms REAL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at);
"""

_SUMMARY_COLS = (
    "id, created_at, filename, category, verdict, agreement, defect_type, confidence, anomaly_score, anomaly_threshold, latency_ms"
)


class InspectionStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, payload: dict) -> None:
        cls = payload.get("classification", {})
        anomaly = payload.get("anomaly", {})
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO inspections (id, created_at, filename, category, verdict, agreement, defect_type, confidence, anomaly_score, anomaly_threshold, latency_ms, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    payload["id"],
                    payload.get("created_at") or now_iso(),
                    payload.get("filename"),
                    payload.get("category"),
                    payload.get("verdict"),
                    payload.get("agreement"),
                    cls.get("defect_type") or cls.get("label"),
                    float(payload.get("confidence") or 0.0),
                    float(anomaly.get("score") or 0.0),
                    float(anomaly.get("threshold") or 0.0),
                    float(payload.get("latency_ms", {}).get("total") or 0.0),
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            conn.commit()

    def list(self, limit: int = 30, offset: int = 0) -> dict:
        limit = max(1, min(int(limit), 200))
        offset = max(0, int(offset))
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0])
            rows = conn.execute(
                f"SELECT {_SUMMARY_COLS} FROM inspections ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["thumbnail_url"] = f"/media/inference/{item['id']}_original.png"
            items.append(item)
        return {"items": items, "total": total, "limit": limit, "offset": offset}

    def get(self, inspection_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if row is None:
            return None
        return json.loads(row["payload"])

    def delete(self, inspection_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM inspections")
            conn.commit()
            return int(cur.rowcount)

    def stats(self) -> dict:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0])
            verdicts = {r[0]: int(r[1]) for r in conn.execute("SELECT verdict, COUNT(*) FROM inspections GROUP BY verdict")}
            by_cat = {r[0]: int(r[1]) for r in conn.execute("SELECT category, COUNT(*) FROM inspections GROUP BY category")}
            avg_latency = conn.execute("SELECT AVG(latency_ms) FROM inspections").fetchone()[0]
        return {
            "total": total,
            "defect": verdicts.get("defect", 0),
            "ok": verdicts.get("ok", 0),
            "by_category": by_cat,
            "avg_latency_ms": float(avg_latency) if avg_latency is not None else None,
        }
