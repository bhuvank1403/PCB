"""SQLite persistence and CSV export for PCB inspection results."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SCHEMA_VERSION = "1"
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n", "＝", "＋", "－", "＠")


def sanitize_csv_cell(value: Any) -> str:
    """Prevent spreadsheet formula injection in exported CSV text cells."""
    text = "" if value is None else str(value)
    if text.startswith(FORMULA_PREFIXES) or text.lstrip().startswith(FORMULA_PREFIXES):
        return "'" + text
    return text


class StorageFullError(OSError):
    pass


class InspectionStore:
    """Thread-safe SQLite store for inspection records, detections, and local artifacts."""

    def __init__(self, db_path: Path | str, artifacts_dir: Path | str | None = None, max_bytes: int | None = None) -> None:
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError("Storage budget must be a positive integer.")
        self.max_bytes = max_bytes
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = (
            Path(artifacts_dir) if artifacts_dir is not None else self.db_path.parent / "artifacts"
        )
        self.orig_dir = self.artifacts_dir / "originals"
        self.ann_dir = self.artifacts_dir / "annotated"
        self.orig_dir.mkdir(parents=True, exist_ok=True)
        self.ann_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        with closing(conn), conn:
            yield conn

    def storage_status(self) -> dict[str, Any]:
        with self._lock:
            files = [self.db_path, Path(str(self.db_path) + "-wal"), Path(str(self.db_path) + "-shm")]
            files.extend(self.orig_dir.glob("*.png"))
            files.extend(self.ann_dir.glob("*.png"))
            used = sum(path.stat().st_size for path in files if path.is_file())
        return {
            "used_bytes": used,
            "limit_bytes": self.max_bytes,
            "warning": self.max_bytes is not None and used >= self.max_bytes * 0.8,
        }

    def checkpoint(self) -> tuple:
        """Explicitly checkpoint the WAL without deleting inspection records."""
        with self._lock, self._connect() as conn:
            return tuple(conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        source TEXT NOT NULL,
                        source_name TEXT NOT NULL,
                        state TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        model_hash TEXT NOT NULL,
                        resolution INTEGER NOT NULL,
                        quality_status TEXT,
                        quality_json TEXT,
                        timing_json TEXT,
                        roi_json TEXT,
                        original_path TEXT,
                        annotated_path TEXT,
                        error TEXT
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        inspection_id INTEGER NOT NULL,
                        class_id INTEGER NOT NULL,
                        class_name TEXT NOT NULL,
                        score REAL NOT NULL,
                        x1 REAL NOT NULL,
                        y1 REAL NOT NULL,
                        x2 REAL NOT NULL,
                        y2 REAL NOT NULL,
                        band TEXT NOT NULL,
                        FOREIGN KEY(inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections(id DESC);"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_detections_insp ON detections(inspection_id);"
                )
                conn.execute(
                    """
                    INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                    """,
                    (SCHEMA_VERSION,),
                )
                conn.commit()

    def save_inspection(
        self,
        result: dict[str, Any],
        original_image: np.ndarray | None = None,
        annotated_image: np.ndarray | None = None,
        save_images: bool = True,
    ) -> int:
        """Persist detections and clean up newly written artifacts if the transaction fails."""
        created = []
        with self._lock:
            if self.max_bytes is not None and self.storage_status()["used_bytes"] >= self.max_bytes:
                raise StorageFullError("Inspection storage budget reached.")
            try:
                return self._save(result, original_image, annotated_image, save_images, created)
            except BaseException:
                for path in created:
                    path.unlink(missing_ok=True)
                raise

    def _save(self, result, original_image, annotated_image, save_images, created):
        orig_rel: str | None = None
        ann_rel: str | None = None

        if save_images:
            uid = uuid.uuid4().hex
            if original_image is not None:
                orig_file = self.orig_dir / f"{uid}.png"
                created.append(orig_file)
                if not cv2.imwrite(str(orig_file), original_image):
                    raise OSError("Could not write original artifact.")
                orig_rel = orig_file.name
            if annotated_image is not None:
                ann_file = self.ann_dir / f"{uid}_ann.png"
                created.append(ann_file)
                if not cv2.imwrite(str(ann_file), annotated_image):
                    raise OSError("Could not write annotated artifact.")
                ann_rel = ann_file.name
        if created and self.max_bytes is not None and self.storage_status()["used_bytes"] > self.max_bytes:
            raise StorageFullError("Inspection artifacts exceed the storage budget.")

        quality = result.get("quality")
        quality_status = quality.get("gate_status") if isinstance(quality, dict) else None

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO inspections (
                        timestamp, source, source_name, state, model_id, model_hash,
                        resolution, quality_status, quality_json, timing_json, roi_json,
                        original_path, annotated_path, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        str(result.get("timestamp_utc", "")),
                        str(result.get("source", "")),
                        str(result.get("source_name", "")),
                        str(result.get("state", "")),
                        str(result.get("model_id", "")),
                        str(result.get("model_hash", "")),
                        int(result.get("resolution", 0)),
                        quality_status,
                        json.dumps(quality) if quality is not None else None,
                        json.dumps(result.get("timings_ms", {})),
                        json.dumps(result.get("roi")) if result.get("roi") is not None else None,
                        orig_rel,
                        ann_rel,
                        result.get("error"),
                    ),
                )
                inspection_id = int(cur.lastrowid)
                det_rows = [
                    (
                        inspection_id,
                        int(d["class_id"]),
                        str(d["class_name"]),
                        float(d["score"]),
                        float(d["x1"]),
                        float(d["y1"]),
                        float(d["x2"]),
                        float(d["y2"]),
                        str(d["band"]),
                    )
                    for d in result.get("detections", [])
                ]
                if det_rows:
                    conn.executemany(
                        """
                        INSERT INTO detections (
                            inspection_id, class_id, class_name, score, x1, y1, x2, y2, band
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        det_rows,
                    )
                conn.commit()
                return inspection_id

    def list_history(self, limit: int = 25, offset: int = 0, *, search="", state="", source="", defect="") -> dict[str, Any]:
        limit = max(1, min(int(limit), 200))
        offset = min(2**63 - 1, max(0, int(offset)))
        where = """WHERE (? = '' OR instr(lower(i.source_name), lower(?)) > 0)
                   AND (? = '' OR i.state = ?) AND (? = '' OR i.source = ?)
                   AND (? = '' OR EXISTS (SELECT 1 FROM detections d
                        WHERE d.inspection_id = i.id AND d.class_name = ?))"""
        filters = (search, search, state, state, source, source, defect, defect)
        with self._lock:
            with self._connect() as conn:
                total = int(conn.execute(f"SELECT COUNT(*) FROM inspections i {where}", filters).fetchone()[0])
                rows = conn.execute(
                    f"""
                    SELECT i.*,
                           (SELECT COUNT(*) FROM detections d WHERE d.inspection_id = i.id) AS total_det,
                           (SELECT COUNT(*) FROM detections d WHERE d.inspection_id = i.id AND d.band = 'high') AS high_det,
                           (SELECT COUNT(*) FROM detections d WHERE d.inspection_id = i.id AND d.band = 'review') AS review_det
                    FROM inspections i
                    {where}
                    ORDER BY i.id DESC
                    LIMIT ? OFFSET ?;
                    """,
                    (*filters, limit, offset),
                ).fetchall()

        items = []
        for r in rows:
            timings = json.loads(r["timing_json"]) if r["timing_json"] else {}
            items.append(
                {
                    "id": int(r["id"]),
                    "timestamp": r["timestamp"],
                    "source": r["source"],
                    "source_name": r["source_name"],
                    "state": r["state"],
                    "model_id": r["model_id"],
                    "resolution": int(r["resolution"]),
                    "quality_status": r["quality_status"],
                    "total_det": int(r["total_det"]),
                    "high_det": int(r["high_det"]),
                    "review_det": int(r["review_det"]),
                    "total_ms": float(timings.get("total_ms", 0.0)),
                    "error": r["error"],
                }
            )
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    def analytics(self, model_hash=None) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            def query(columns, suffix, detections=False):
                join = " JOIN detections d ON d.inspection_id=i.id" if detections else ""
                sql = f"SELECT {columns} FROM inspections i{join} WHERE (? IS NULL OR model_hash=?) {suffix}"
                return conn.execute(sql, (model_hash, model_hash))

            states = dict(query("state, count(*)", "GROUP BY state"))
            classes = dict(query("class_name, count(*)", "GROUP BY class_name", True))
            bands = dict(query("band, count(*)", "GROUP BY band", True))
            recent = query("id, timing_json", "ORDER BY id DESC LIMIT 20").fetchall()
        return {
            "inspection_count": sum(states.values()), "states": states, "classes": classes, "bands": bands,
            "recent": [{"id": row[0], "total_ms": json.loads(row[1] or "{}").get("total_ms")}
                       for row in reversed(recent)],
        }

    def get_inspection(self, inspection_id: int) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM inspections WHERE id = ?;", (int(inspection_id),)
                ).fetchone()
                if row is None:
                    return None
                det_rows = conn.execute(
                    "SELECT * FROM detections WHERE inspection_id = ? ORDER BY score DESC;",
                    (int(inspection_id),),
                ).fetchall()

        return {
            "id": int(row["id"]),
            "timestamp": row["timestamp"],
            "source": row["source"],
            "source_name": row["source_name"],
            "state": row["state"],
            "model_id": row["model_id"],
            "model_hash": row["model_hash"],
            "resolution": int(row["resolution"]),
            "quality_status": row["quality_status"],
            "quality": json.loads(row["quality_json"]) if row["quality_json"] else None,
            "timings_ms": json.loads(row["timing_json"]) if row["timing_json"] else {},
            "roi": json.loads(row["roi_json"]) if row["roi_json"] else None,
            "has_original": bool(row["original_path"]),
            "has_annotated": bool(row["annotated_path"]),
            "error": row["error"],
            "detections": [
                {
                    "id": int(d["id"]),
                    "class_id": int(d["class_id"]),
                    "class_name": d["class_name"],
                    "score": float(d["score"]),
                    "x1": float(d["x1"]),
                    "y1": float(d["y1"]),
                    "x2": float(d["x2"]),
                    "y2": float(d["y2"]),
                    "band": d["band"],
                }
                for d in det_rows
            ],
        }

    def get_image_bytes(self, inspection_id: int, kind: str) -> bytes | None:
        if kind not in ("original", "annotated"):
            return None
        col = "original_path" if kind == "original" else "annotated_path"
        base = self.orig_dir if kind == "original" else self.ann_dir
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    f"SELECT {col} FROM inspections WHERE id = ?;", (int(inspection_id),)
                ).fetchone()
        if row is None or not row[col]:
            return None
        target = (base / Path(row[col]).name).resolve()
        if not target.is_file() or target.parent != base.resolve():
            return None
        return target.read_bytes()

    def export_csv(self) -> str:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT i.id, i.timestamp, i.source, i.source_name, i.state,
                           i.model_id, i.model_hash, i.resolution, i.quality_status, i.timing_json, i.error,
                           COUNT(d.id) AS total_det,
                           SUM(CASE WHEN d.band = 'high' THEN 1 ELSE 0 END) AS high_det,
                           SUM(CASE WHEN d.band = 'review' THEN 1 ELSE 0 END) AS review_det
                    FROM inspections i
                    LEFT JOIN detections d ON d.inspection_id = i.id
                    GROUP BY i.id
                    ORDER BY i.id DESC;
                    """
                ).fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "timestamp",
                "source",
                "source_name",
                "state",
                "model_id", "model_hash",
                "resolution",
                "quality_status",
                "total_detections",
                "high_detections",
                "review_detections",
                "inference_ms",
                "total_ms",
                "error",
            ]
        )
        for r in rows:
            timings = json.loads(r["timing_json"]) if r["timing_json"] else {}
            writer.writerow(
                [
                    int(r["id"]),
                    sanitize_csv_cell(r["timestamp"]),
                    sanitize_csv_cell(r["source"]),
                    sanitize_csv_cell(r["source_name"]),
                    sanitize_csv_cell(r["state"]),
                    sanitize_csv_cell(r["model_id"]), sanitize_csv_cell(r["model_hash"]),
                    int(r["resolution"]),
                    sanitize_csv_cell(r["quality_status"] or ""),
                    int(r["total_det"] or 0),
                    int(r["high_det"] or 0),
                    int(r["review_det"] or 0),
                    round(float(timings.get("inference_ms", 0.0)), 3),
                    round(float(timings.get("total_ms", 0.0)), 3),
                    sanitize_csv_cell(r["error"] or ""),
                ]
            )
        return buf.getvalue()
