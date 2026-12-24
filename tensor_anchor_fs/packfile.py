"""Packfile manager: fixed-capacity aggregated data files (or one file per record)."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

from .config import Config

_PACK_RE = re.compile(r"^pack_(\d+)\.dat$")


def _pack_index(path: Path) -> int | None:
    m = _PACK_RE.match(path.name)
    return int(m.group(1)) if m else None


class PackfileManager:
    """Appends records to pack_XXXX.dat files, rotating at pack_max_size.

    Records are located by (pack_id, offset, length). fsync is deferred to
    ``sync()`` so a whole save transaction is flushed before the manifest is
    published.
    """

    def __init__(
        self,
        packs_dir: str | Path,
        config: Config,
        per_tensor: bool = False,
        start_new_pack: bool = False,
    ):
        self.packs_dir = Path(packs_dir)
        self.packs_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.per_tensor = per_tensor
        self.start_new_pack = start_new_pack
        self._lock = threading.Lock()
        self._file = None
        self._pack_id: str | None = None
        self._offset = 0
        self._last_index = 0
        self._open_existing()

    # -- internal ----------------------------------------------------------
    def _open_existing(self) -> None:
        packs = self.list_packs()
        if not packs:
            return
        by_index = sorted(((p.name, _pack_index(p)) for p in packs), key=lambda x: x[1])
        self._last_index = by_index[-1][1]
        if self.start_new_pack or self.per_tensor:
            return
        last_path = self.packs_dir / by_index[-1][0]
        size = last_path.stat().st_size
        if 0 < size < self.config.pack_max_size:
            self._pack_id = last_path.name
            self._offset = size
            self._file = open(last_path, "ab")

    def _close_current(self, fsync: bool = False) -> None:
        if self._file is not None:
            self._file.flush()
            if fsync:
                os.fsync(self._file.fileno())
            self._file.close()
            self._file = None
            self._pack_id = None
            self._offset = 0

    def _new_pack_locked(self) -> None:
        self._close_current(fsync=True)
        self._last_index += 1
        self._pack_id = f"pack_{self._last_index:04d}.dat"
        self._file = open(self.packs_dir / self._pack_id, "wb")
        self._offset = 0

    # -- public API --------------------------------------------------------
    def append(self, data: bytes | bytearray | memoryview) -> tuple[str, int, int]:
        """Append a record; returns (pack_id, offset, length)."""
        payload = bytes(data)
        with self._lock:
            if self.per_tensor:
                self._new_pack_locked()
            elif self._pack_id is None:
                self._new_pack_locked()
            elif self._offset > 0 and self._offset + len(payload) > self.config.pack_max_size:
                self._new_pack_locked()
            offset = self._offset
            self._file.write(payload)
            self._file.flush()
            self._offset += len(payload)
            pack_id = self._pack_id
            if self.per_tensor:
                self._close_current(fsync=True)
            return pack_id, offset, len(payload)

    def read(self, pack_id: str, offset: int, length: int) -> bytes:
        if not isinstance(pack_id, str) or not _PACK_RE.match(pack_id):
            raise ValueError(f"invalid pack_id: {pack_id!r}")
        path = self.packs_dir / pack_id
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(length)
        if len(data) != length:
            raise IOError(
                f"short read from {pack_id} at {offset}+{length}: got {len(data)} bytes"
            )
        return data

    def sync(self) -> None:
        """Flush and fsync the currently open pack file."""
        with self._lock:
            if self._file is not None:
                self._file.flush()
                os.fsync(self._file.fileno())

    def list_packs(self) -> list[Path]:
        packs = [p for p in self.packs_dir.iterdir() if p.is_file() and _PACK_RE.match(p.name)]
        return sorted(packs, key=lambda p: _pack_index(p) or 0)

    def pack_sizes(self) -> dict[str, int]:
        return {p.name: p.stat().st_size for p in self.list_packs()}

    def close(self) -> None:
        with self._lock:
            self._close_current(fsync=False)
