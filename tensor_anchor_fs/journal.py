"""Auxiliary write-ahead journal (journal/write.log).

Records begin/commit/abort events of save transactions as JSON lines. The
manifest's atomic rename remains the single commit point; the journal is used
to locate in-flight transactions after a crash and as a diagnostic record.
Torn trailing lines (crash mid-write) are ignored on read.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class Journal:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("ts", time.time())
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def begin(self, txn_id: str, checkpoint_id: str | None = None, **info: Any) -> None:
        self._append({"event": "begin", "txn": txn_id, "checkpoint_id": checkpoint_id, **info})

    def commit(self, txn_id: str) -> None:
        self._append({"event": "commit", "txn": txn_id})

    def abort(self, txn_id: str, reason: str | None = None) -> None:
        self._append({"event": "abort", "txn": txn_id, "reason": reason})

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        out: list[dict[str, Any]] = []
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn tail line after a crash
                if isinstance(rec, dict) and "txn" in rec and "event" in rec:
                    out.append(rec)
        return out

    def pending_transactions(self) -> list[str]:
        """Transaction ids that have a begin entry without commit/abort."""
        pending: list[str] = []
        for rec in self.entries():
            txn = rec["txn"]
            if rec["event"] == "begin":
                if txn not in pending:
                    pending.append(txn)
            elif rec["event"] in ("commit", "abort"):
                if txn in pending:
                    pending.remove(txn)
        return pending
