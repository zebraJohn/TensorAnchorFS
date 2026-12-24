"""Checkpoint manifests: self-contained, checksummed, atomically published.

A manifest is the system's single commit point and source of truth. It embeds
every anchor record (including DELTA base chains) needed to restore the
checkpoint, so an SQLite index can always be rebuilt from manifests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_CHECKPOINT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MANIFEST_SUFFIX = ".manifest"

# Fixed key order so checksum computation is deterministic.
_ANCHOR_FIELDS = (
    "content_hash",
    "dtype",
    "shape",
    "data_size",
    "storage_type",
    "pack_id",
    "offset",
    "length",
    "codec",
    "transform",
    "base_hash",
    "delta_hash",
    "chain_len",
)


class ManifestCorruptedError(Exception):
    """Raised when a manifest fails JSON parsing or checksum verification."""


@dataclass
class AnchorRecord:
    content_hash: str
    dtype: str
    shape: list[int]
    data_size: int
    storage_type: str  # "FULL" | "DELTA"
    pack_id: str
    offset: int
    length: int
    codec: str = "none"
    transform: str = "none"
    base_hash: str | None = None
    delta_hash: str | None = None
    chain_len: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: d[k] for k in _ANCHOR_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnchorRecord":
        return cls(
            content_hash=data["content_hash"],
            dtype=data["dtype"],
            shape=list(data["shape"]),
            data_size=int(data["data_size"]),
            storage_type=data["storage_type"],
            pack_id=data["pack_id"],
            offset=int(data["offset"]),
            length=int(data["length"]),
            codec=data.get("codec", "none"),
            transform=data.get("transform", "none"),
            base_hash=data.get("base_hash"),
            delta_hash=data.get("delta_hash"),
            chain_len=int(data.get("chain_len", 0)),
        )


def validate_checkpoint_id(checkpoint_id: str) -> str:
    if not isinstance(checkpoint_id, str) or not _CHECKPOINT_ID_RE.match(checkpoint_id):
        raise ValueError(f"invalid checkpoint_id: {checkpoint_id!r}")
    return checkpoint_id


def compute_manifest_checksum(manifest: dict[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "checksum"}
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":
        return  # directory fsync is not available on Windows
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class ManifestStore:
    def __init__(self, checkpoints_dir: str | Path):
        self.dir = Path(checkpoints_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, checkpoint_id: str) -> Path:
        validate_checkpoint_id(checkpoint_id)
        return self.dir / f"{checkpoint_id}{_MANIFEST_SUFFIX}"

    def exists(self, checkpoint_id: str) -> bool:
        return self.path_for(checkpoint_id).is_file()

    def publish(self, manifest: dict[str, Any]) -> Path:
        """Write temp file + fsync + atomic rename (the commit point)."""
        checkpoint_id = validate_checkpoint_id(manifest["checkpoint_id"])
        data = dict(manifest)
        data["checksum"] = compute_manifest_checksum(data)
        target = self.path_for(checkpoint_id)
        tmp = target.with_name(
            f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            with open(tmp, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
            _fsync_dir(self.dir)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return target

    def load(self, checkpoint_id: str) -> dict[str, Any]:
        path = self.path_for(checkpoint_id)
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ManifestCorruptedError(f"corrupt manifest {checkpoint_id}: {exc}") from exc
        if not isinstance(data, dict) or "checksum" not in data:
            raise ManifestCorruptedError(f"manifest {checkpoint_id} missing checksum")
        if data["checksum"] != compute_manifest_checksum(data):
            raise ManifestCorruptedError(f"checksum mismatch for manifest {checkpoint_id}")
        return data

    def list_ids(self) -> list[str]:
        ids = []
        for p in self.dir.iterdir():
            if p.is_file() and p.name.endswith(_MANIFEST_SUFFIX) and not p.name.startswith("."):
                ids.append(p.name[: -len(_MANIFEST_SUFFIX)])
        return sorted(ids)

    def remove(self, checkpoint_id: str) -> None:
        path = self.path_for(checkpoint_id)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        _fsync_dir(self.dir)
