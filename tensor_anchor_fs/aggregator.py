"""Adaptive aggregation: size classes, double buffering, background writes.

Records are classified by their *uncompressed* tensor size:
  small  (< small_threshold)            -> buffered, flushed in batches
  medium (small_threshold..medium_threshold) -> buffered, flushed in batches
  large  (> medium_threshold)           -> written directly as a big contiguous chunk

Buffers are double-buffered: while a snapshot of one buffer is being written
on the background writer thread, the active buffer keeps accepting records.
When aggregation is disabled, each record is written to its own pack file.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .config import Config
from .packfile import PackfileManager


@dataclass
class Location:
    pack_id: str
    offset: int
    length: int
    codec: str = "none"


class AggregationWriter:
    def __init__(self, pack_manager: PackfileManager, config: Config):
        self.pack_manager = pack_manager
        self.config = config
        self._results: dict[str, Location] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._futures = []
        self._buffers: dict[str, list[tuple[str, bytes, str]]] = {"small": [], "medium": []}
        self._buffer_sizes: dict[str, int] = {"small": 0, "medium": 0}
        if config.enable_aggregation:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tafs-writer")

    # -- classification ----------------------------------------------------
    def _size_class(self, raw_size: int) -> str:
        if raw_size < self.config.small_threshold:
            return "small"
        if raw_size <= self.config.medium_threshold:
            return "medium"
        return "large"

    # -- submission --------------------------------------------------------
    def submit(
        self,
        record_id: str,
        payload: bytes | bytearray | memoryview,
        codec: str = "none",
        raw_size: int | None = None,
    ) -> None:
        """Queue one encoded record. ``payload`` is already in its stored (possibly
        compressed) form; ``raw_size`` is the uncompressed size used for grouping."""
        data = bytes(payload)
        if raw_size is None:
            raw_size = len(data)

        if not self.config.enable_aggregation:
            pack_id, offset, length = self.pack_manager.append(data)
            self._results[record_id] = Location(pack_id, offset, length, codec)
            return

        cls = self._size_class(raw_size)
        if cls == "large":
            self._submit_blob([(record_id, data, codec)])
            return

        known = {rid for rid, _, _ in self._buffers[cls]}
        if record_id in known:
            raise ValueError(f"duplicate record id in batch: {record_id}")
        self._buffers[cls].append((record_id, data, codec))
        self._buffer_sizes[cls] += len(data)
        if self._buffer_sizes[cls] >= self.config.buffer_flush_size:
            self._flush_class(cls)

    def _flush_class(self, cls: str) -> None:
        records = self._buffers[cls]
        if not records:
            return
        # Double buffering: swap in a fresh active buffer, hand the snapshot
        # to the single background writer thread.
        self._buffers[cls] = []
        self._buffer_sizes[cls] = 0
        self._submit_blob(records)

    def _submit_blob(self, records: list[tuple[str, bytes, str]]) -> None:
        assert self._executor is not None
        self._futures.append(self._executor.submit(self._write_blob, records))

    def _write_blob(self, records: list[tuple[str, bytes, str]]) -> dict[str, Location]:
        blob = b"".join(payload for _, payload, _ in records)
        pack_id, base_offset, _ = self.pack_manager.append(blob)
        out: dict[str, Location] = {}
        rel = 0
        for rid, payload, codec in records:
            out[rid] = Location(pack_id, base_offset + rel, len(payload), codec)
            rel += len(payload)
        return out

    def finish(self) -> dict[str, Location]:
        """Flush remaining buffers, wait for all writes and return locations."""
        try:
            if self.config.enable_aggregation:
                self._flush_class("small")
                self._flush_class("medium")
                futures, self._futures = self._futures, []
                for fut in futures:
                    self._results.update(fut.result())
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
        return dict(self._results)
