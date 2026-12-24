"""SQLite derived index.

The SQLite database is a *derived cache*, not the source of truth: it can be
rebuilt at any time from committed manifests (``ManifestStore``). Writes are
serialized under a lock and executed as batched transactions (WAL mode).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .manifest import AnchorRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tensor_anchor (
    content_hash TEXT PRIMARY KEY,
    dtype TEXT NOT NULL,
    shape TEXT NOT NULL,
    data_size INTEGER NOT NULL,
    storage_type TEXT NOT NULL,
    pack_id TEXT NOT NULL,
    offset INTEGER NOT NULL,
    length INTEGER NOT NULL,
    codec TEXT NOT NULL,
    transform TEXT NOT NULL DEFAULT 'none',
    base_hash TEXT,
    delta_hash TEXT,
    chain_len INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS checkpoint (
    checkpoint_id TEXT PRIMARY KEY,
    step INTEGER,
    parent_id TEXT,
    manifest_path TEXT,
    create_time TEXT
);
CREATE TABLE IF NOT EXISTS checkpoint_tensor (
    checkpoint_id TEXT NOT NULL,
    tensor_name TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (checkpoint_id, tensor_name)
);
"""

_ANCHOR_COLUMNS = (
    "content_hash, dtype, shape, data_size, storage_type, pack_id, offset, "
    "length, codec, transform, base_hash, delta_hash, chain_len"
)


class IndexManager:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            cols = {
                r[1]
                for r in self._conn.execute("PRAGMA table_info(tensor_anchor)").fetchall()
            }
            if "transform" not in cols:  # migrate pre-transform databases
                self._conn.execute(
                    "ALTER TABLE tensor_anchor ADD COLUMN transform TEXT NOT NULL DEFAULT 'none'"
                )
            self._conn.commit()

    # -- internal ----------------------------------------------------------
    @staticmethod
    def _anchor_row(rec: AnchorRecord) -> tuple:
        return (
            rec.content_hash,
            rec.dtype,
            json.dumps(rec.shape),
            rec.data_size,
            rec.storage_type,
            rec.pack_id,
            rec.offset,
            rec.length,
            rec.codec,
            rec.transform,
            rec.base_hash,
            rec.delta_hash,
            rec.chain_len,
        )

    def _insert_manifest(self, manifest: dict[str, Any]) -> None:
        conn = self._conn
        cid = manifest["checkpoint_id"]
        conn.execute(
            "INSERT OR REPLACE INTO checkpoint "
            "(checkpoint_id, step, parent_id, manifest_path, create_time) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                cid,
                manifest.get("step"),
                manifest.get("parent"),
                str(self.db_path.parent.parent / "checkpoints" / f"{cid}.manifest"),
                manifest.get("create_time"),
            ),
        )
        conn.execute("DELETE FROM checkpoint_tensor WHERE checkpoint_id = ?", (cid,))
        conn.executemany(
            "INSERT INTO checkpoint_tensor (checkpoint_id, tensor_name, content_hash) "
            "VALUES (?, ?, ?)",
            [(cid, name, h) for name, h in manifest.get("tensors", {}).items()],
        )
        anchors = manifest.get("anchors", {})
        conn.executemany(
            f"INSERT OR REPLACE INTO tensor_anchor ({_ANCHOR_COLUMNS}) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [self._anchor_row(AnchorRecord.from_dict(anchors[h])) for h in anchors],
        )

    # -- write API ---------------------------------------------------------
    def upsert_checkpoint(self, manifest: dict[str, Any]) -> None:
        with self._lock:
            with self._conn:
                self._insert_manifest(manifest)

    def remove_checkpoint(self, checkpoint_id: str) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM checkpoint WHERE checkpoint_id = ?", (checkpoint_id,))
                self._conn.execute(
                    "DELETE FROM checkpoint_tensor WHERE checkpoint_id = ?", (checkpoint_id,)
                )

    def rebuild(self, manifests: Iterable[dict[str, Any]]) -> None:
        """Drop all derived rows and re-derive them from committed manifests."""
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM tensor_anchor")
                self._conn.execute("DELETE FROM checkpoint")
                self._conn.execute("DELETE FROM checkpoint_tensor")
                for manifest in manifests:
                    self._insert_manifest(manifest)

    def sweep_anchors(self, live_hashes: set[str]) -> int:
        """Delete anchor rows not present in ``live_hashes``; returns count removed."""
        with self._lock:
            with self._conn:
                rows = self._conn.execute("SELECT content_hash FROM tensor_anchor").fetchall()
                dead = [r["content_hash"] for r in rows if r["content_hash"] not in live_hashes]
                if dead:
                    self._conn.executemany(
                        "DELETE FROM tensor_anchor WHERE content_hash = ?",
                        [(h,) for h in dead],
                    )
                return len(dead)

    # -- read API ----------------------------------------------------------
    def get_anchor(self, content_hash: str) -> AnchorRecord | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_ANCHOR_COLUMNS} FROM tensor_anchor WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["shape"] = json.loads(data["shape"])
        return AnchorRecord.from_dict(data)

    def has_anchor(self, content_hash: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM tensor_anchor WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return row is not None

    def anchor_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM tensor_anchor").fetchone()[0])

    def anchor_hashes(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT content_hash FROM tensor_anchor").fetchall()
        return {r["content_hash"] for r in rows}

    def checkpoint_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT checkpoint_id FROM checkpoint ORDER BY checkpoint_id"
            ).fetchall()
        return [r["checkpoint_id"] for r in rows]

    def list_checkpoints(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT checkpoint_id, step, parent_id, manifest_path, create_time "
                "FROM checkpoint ORDER BY checkpoint_id"
            ).fetchall()
        return [dict(r) for r in rows]

    def checkpoint_tensors(self, checkpoint_id: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT tensor_name, content_hash FROM checkpoint_tensor "
                "WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchall()
        return {r["tensor_name"]: r["content_hash"] for r in rows}

    def stats(self) -> dict[str, int]:
        with self._lock:
            anchors = self._conn.execute(
                "SELECT storage_type, COUNT(*) AS n, COALESCE(SUM(length), 0) AS b "
                "FROM tensor_anchor GROUP BY storage_type"
            ).fetchall()
            refs = self._conn.execute("SELECT COUNT(*) FROM checkpoint_tensor").fetchone()[0]
            ckpts = self._conn.execute("SELECT COUNT(*) FROM checkpoint").fetchone()[0]
        full = sum(r["n"] for r in anchors if r["storage_type"] == "FULL")
        delta = sum(r["n"] for r in anchors if r["storage_type"] == "DELTA")
        stored = sum(r["b"] for r in anchors)
        return {
            "checkpoint_count": int(ckpts),
            "unique_anchors": full + delta,
            "full_records": int(full),
            "delta_records": int(delta),
            "stored_bytes": int(stored),
            "tensor_refs": int(refs),
        }

    def journal_mode(self) -> str:
        with self._lock:
            return str(self._conn.execute("PRAGMA journal_mode").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
