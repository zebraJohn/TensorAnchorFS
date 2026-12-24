"""TensorAnchorFS engine: content-addressed, tensor-anchored checkpoint storage.

Save flow (per plan):
  1. anchor tensors: zero-copy raw bytes -> SHA-256 content hash (uncompressed)
  2. dedup: existing content -> REF (reuse existing anchor)
  3. changed content -> adaptive decision FULL vs XOR DELTA (delta_alpha, chain K)
  4. adaptive aggregation / background writes into Packfile
  5. fsync packfile -> publish Manifest atomically (single commit point)
  6. SQLite derived index updated in the background (failure does not affect commit;
     it is rebuilt from manifests)
"""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from . import gc as _gc
from .aggregator import AggregationWriter
from .codec import compress, decompress
from .config import Config
from .delta import apply_xor_delta, xor_bytes
from .gc import CompactionStats
from .index_manager import IndexManager
from .journal import Journal
from .manifest import AnchorRecord, ManifestStore, validate_checkpoint_id
from .packfile import PackfileManager
from .tensors import (
    decode_structure,
    dtype_element_size,
    dtype_name,
    encode_structure,
    hash_bytes,
    raw_tensor_bytes_view,
    tensor_from_bytes,
)
from .transforms import apply_inverse_transform, apply_transform


class IntegrityError(Exception):
    """Raised when stored data fails content/integrity verification."""


@dataclass
class SaveStats:
    checkpoint_id: str
    tensor_count: int = 0
    logical_bytes: int = 0
    written_records: int = 0
    written_bytes: int = 0
    full_count: int = 0
    delta_count: int = 0
    ref_count: int = 0
    elapsed: float = 0.0


@dataclass
class _PendingRecord:
    content_hash: str
    payload: bytes
    codec: str
    raw_size: int
    dtype: str
    shape: list[int]
    storage_type: str = "FULL"
    base_hash: str | None = None
    delta_hash: str | None = None
    chain_len: int = 0
    transform: str = "none"


class TensorAnchorFS:
    def __init__(self, root: str | Path, config: Config | dict | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("checkpoints", "packs", "index", "journal"):
            (self.root / sub).mkdir(exist_ok=True)

        cfg_path = self.root / "config.json"
        if isinstance(config, Config):
            self.config = config
        elif isinstance(config, dict):
            self.config = Config.from_dict(config)
        elif config is None and cfg_path.exists():
            self.config = Config.load(cfg_path)
        else:
            self.config = Config()
        cfg_path.write_text(
            json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self.manifests = ManifestStore(self.root / "checkpoints")
        self.pack_manager = PackfileManager(
            self.root / "packs", self.config, per_tensor=not self.config.enable_aggregation
        )
        self.index = IndexManager(self.root / "index" / "tensor_index.db")
        self.journal = Journal(self.root / "journal" / "write.log")
        self._reconcile_index()

    # ------------------------------------------------------------------
    # index reconcile (SQLite is a derived cache)
    # ------------------------------------------------------------------
    def _rebuild_index(self) -> None:
        manifests = [self.manifests.load(cid) for cid in self.manifests.list_ids()]
        self.index.rebuild(manifests)

    def _reconcile_index(self) -> None:
        manifest_ids = self.manifests.list_ids()
        if self.index.checkpoint_ids() != manifest_ids:
            self._rebuild_index()
            return
        expected: set[str] = set()
        for cid in manifest_ids:
            expected.update(self.manifests.load(cid).get("anchors", {}).keys())
        if self.index.anchor_hashes() != expected:
            self._rebuild_index()

    def _latest_checkpoint_id(self) -> str | None:
        ids = self.manifests.list_ids()
        if not ids:
            return None
        return max(
            ids,
            key=lambda cid: (self.manifests.path_for(cid).stat().st_mtime_ns, cid),
        )

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------
    def save(
        self,
        checkpoint_id: str,
        state_dict: Any = None,
        step: int | None = None,
        parent: str | None = None,
    ) -> SaveStats:
        validate_checkpoint_id(checkpoint_id)
        if state_dict is None:
            raise TypeError("state_dict must not be None")
        if self.manifests.exists(checkpoint_id):
            raise FileExistsError(f"checkpoint already exists: {checkpoint_id}")

        t0 = time.perf_counter()

        # Flat dict[str, Tensor] keeps plan-style manifest tensor names; any
        # other nested structure (model+optimizer) is encoded with structure meta.
        if isinstance(state_dict, dict) and all(
            isinstance(v, torch.Tensor) for v in state_dict.values()
        ):
            structure = None
            tensors = dict(state_dict)
        else:
            structure, tensors = encode_structure(state_dict)

        if parent is not None:
            if not self.manifests.exists(parent):
                raise FileNotFoundError(f"parent checkpoint not found: {parent}")
        else:
            parent = self._latest_checkpoint_id()
        parent_manifest = self.manifests.load(parent) if parent else None
        parent_anchors: dict[str, dict] = (
            parent_manifest.get("anchors", {}) if parent_manifest else {}
        )
        parent_tensors: dict[str, str] = (
            parent_manifest.get("tensors", {}) if parent_manifest else {}
        )

        txn_id = f"{checkpoint_id}-{uuid.uuid4().hex[:12]}"
        self.journal.begin(txn_id, checkpoint_id=checkpoint_id, step=step, parent=parent)
        try:
            manifest, pending, logical_bytes, ref_count = self._save_impl(
                checkpoint_id=checkpoint_id,
                tensors=tensors,
                structure=structure,
                step=step,
                parent=parent,
                parent_anchors=parent_anchors,
                parent_tensors=parent_tensors,
            )
        except BaseException as exc:
            self.journal.abort(txn_id, reason=f"{type(exc).__name__}: {exc}")
            raise
        self.journal.commit(txn_id)

        # ---- derived index (best effort, rebuildable) ---------------------
        try:
            self.index.upsert_checkpoint(manifest)
        except Exception:
            try:
                self._rebuild_index()
            except Exception:
                pass  # startup reconcile will retry from manifests

        full_count = sum(1 for r in pending.values() if r.storage_type == "FULL")
        delta_count = sum(1 for r in pending.values() if r.storage_type == "DELTA")
        return SaveStats(
            checkpoint_id=checkpoint_id,
            tensor_count=len(tensors),
            logical_bytes=logical_bytes,
            written_records=len(pending),
            written_bytes=sum(len(r.payload) for r in pending.values()),
            full_count=full_count,
            delta_count=delta_count,
            ref_count=ref_count,
            elapsed=time.perf_counter() - t0,
        )

    def _parallel_map(self, func, items):
        """Run ``func`` over ``items`` with up to ``config.max_workers`` threads.

        hashlib, zstandard and numpy bitops release the GIL, so threads give
        real parallelism. Results keep the input order (deterministic layout).
        """
        items = list(items)
        if not items:
            return []
        try:
            workers = int(self.config.max_workers)
        except (TypeError, ValueError):
            workers = 1
        workers = max(1, min(workers, len(items)))
        if workers <= 1:
            return [func(item) for item in items]
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="tafs-save"
        ) as executor:
            return list(executor.map(func, items))

    def _save_impl(
        self,
        *,
        checkpoint_id: str,
        tensors: dict[str, torch.Tensor],
        structure: dict | None,
        step: int | None,
        parent: str | None,
        parent_anchors: dict[str, dict],
        parent_tensors: dict[str, str],
    ) -> tuple[dict, dict[str, _PendingRecord], int, int]:
        codec = self.config.codec
        level = self.config.compression_level
        pending: dict[str, _PendingRecord] = {}
        ref_hashes: set[str] = set()
        seen: set[str] = set()
        tensors_map: dict[str, str] = {}
        logical_bytes = 0
        ref_count = 0

        # ---- Phase A: zero-copy raw views + parallel content hashing ------
        tensor_items = []
        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"state_dict value for {name!r} is not a torch.Tensor")
            raw_view = raw_tensor_bytes_view(tensor)
            raw_size = len(raw_view)
            logical_bytes += raw_size
            tensor_items.append(
                (
                    name,
                    raw_view,
                    raw_size,
                    tensor.element_size(),
                    dtype_name(tensor.dtype),
                    list(tensor.shape),
                )
            )
        hashes = self._parallel_map(lambda item: hash_bytes(item[1]), tensor_items)

        # ---- Phase B: sequential REF/dedup decisions (cheap in-memory) ----
        existing_hashes = (
            self.index.anchor_hashes() if self.config.enable_dedup else set()
        )
        plan_items = []
        for item, content_hash in zip(tensor_items, hashes):
            name, raw_view, raw_size, element_size, dtype, shape = item
            tensors_map[name] = content_hash
            if content_hash in seen:
                ref_count += 1
                continue
            seen.add(content_hash)
            if self.config.enable_dedup and content_hash in existing_hashes:
                ref_count += 1
                ref_hashes.add(content_hash)
                continue
            plan_items.append(
                (content_hash, raw_view, raw_size, element_size, dtype, shape, name)
            )

        # ---- Phase C: parallel FULL/DELTA planning + compression ----------
        if plan_items:
            def _plan(item):
                content_hash, raw_view, raw_size, element_size, dtype, shape, name = item
                rec = self._plan_record(
                    content_hash=content_hash,
                    raw_view=raw_view,
                    raw_size=raw_size,
                    element_size=element_size,
                    dtype=dtype,
                    shape=shape,
                    tensor_name=name,
                    parent_tensors=parent_tensors,
                    parent_anchors=parent_anchors,
                    codec=codec,
                    level=level,
                )
                return content_hash, rec

            for content_hash, rec in self._parallel_map(_plan, plan_items):
                pending[content_hash] = rec

        # ---- write physical records through adaptive aggregation ----------
        anchors_out: dict[str, dict] = {}
        if pending:
            writer = AggregationWriter(self.pack_manager, self.config)
            for rec in pending.values():
                writer.submit(rec.content_hash, rec.payload, rec.codec, rec.raw_size)
            locations = writer.finish()
            self.pack_manager.sync()
            for h, rec in pending.items():
                loc = locations[h]
                anchor = AnchorRecord(
                    content_hash=h,
                    dtype=rec.dtype,
                    shape=rec.shape,
                    data_size=rec.raw_size,
                    storage_type=rec.storage_type,
                    pack_id=loc.pack_id,
                    offset=loc.offset,
                    length=loc.length,
                    codec=rec.codec,
                    transform=rec.transform,
                    base_hash=rec.base_hash,
                    delta_hash=rec.delta_hash,
                    chain_len=rec.chain_len,
                )
                anchors_out[h] = anchor.to_dict()

        # Manifest is self-contained: embed full anchor closure (incl. DELTA bases).
        for h in ref_hashes:
            self._add_anchor_chain(anchors_out, h, parent_anchors)
        for rec in pending.values():
            if rec.storage_type == "DELTA" and rec.base_hash:
                self._add_anchor_chain(anchors_out, rec.base_hash, parent_anchors)

        manifest = {
            "format": 1,
            "checkpoint_id": checkpoint_id,
            "step": step,
            "parent": parent,
            "create_time": datetime.now().isoformat(),
            "structure": structure,
            "tensors": tensors_map,
            "anchors": {h: anchors_out[h] for h in sorted(anchors_out)},
        }

        # ---- commit: atomic manifest publish (the single commit point) ----
        self.manifests.publish(manifest)
        return manifest, pending, logical_bytes, ref_count

    def _plan_record(
        self,
        *,
        content_hash: str,
        raw_view: memoryview,
        raw_size: int,
        element_size: int,
        dtype: str,
        shape: list[int],
        tensor_name: str,
        parent_tensors: dict[str, str],
        parent_anchors: dict[str, dict],
        codec: str,
        level: int,
    ) -> _PendingRecord:
        """Decide FULL vs DELTA (XOR bit-delta) for a new content record."""
        full_transform = self.config.full_transform if codec != "none" else "none"
        full_payload = compress(
            apply_transform(raw_view, element_size, full_transform), codec, level
        )

        if self.config.enable_delta and parent_tensors:
            base_hash = parent_tensors.get(tensor_name)
            base_dict = parent_anchors.get(base_hash) if base_hash else None
            if (
                base_dict is not None
                and base_dict["dtype"] == dtype
                and base_dict["shape"] == shape
                and int(base_dict["data_size"]) == raw_size
            ):
                chain_len = int(base_dict.get("chain_len", 0)) + 1
                if chain_len <= self.config.max_delta_chain:
                    base_raw = self._materialize(base_hash, parent_anchors, {})
                    delta_bytes = xor_bytes(base_raw, raw_view)
                    delta_transform = (
                        self.config.delta_transform if codec != "none" else "none"
                    )
                    delta_encoded = apply_transform(
                        delta_bytes, element_size, delta_transform
                    )
                    delta_payload = compress(delta_encoded, codec, level)
                    if len(delta_payload) < self.config.delta_alpha * len(full_payload):
                        return _PendingRecord(
                            content_hash=content_hash,
                            payload=delta_payload,
                            codec=codec,
                            raw_size=raw_size,
                            dtype=dtype,
                            shape=shape,
                            storage_type="DELTA",
                            base_hash=base_hash,
                            delta_hash=hash_bytes(delta_bytes),
                            chain_len=chain_len,
                            transform=delta_transform,
                        )

        return _PendingRecord(
            content_hash=content_hash,
            payload=full_payload,
            codec=codec,
            raw_size=raw_size,
            dtype=dtype,
            shape=shape,
            storage_type="FULL",
            transform=full_transform,
        )

    def _add_anchor_chain(
        self, anchors_out: dict[str, dict], start_hash: str, parent_anchors: dict[str, dict]
    ) -> None:
        stack = [start_hash]
        while stack:
            h = stack.pop()
            if h in anchors_out:
                continue
            if h in parent_anchors:
                rec = AnchorRecord.from_dict(parent_anchors[h])
            else:
                rec = self.index.get_anchor(h)
            if rec is None:
                raise IntegrityError(f"missing anchor record for content hash {h}")
            anchors_out[h] = rec.to_dict()
            if rec.storage_type == "DELTA" and rec.base_hash:
                stack.append(rec.base_hash)

    # ------------------------------------------------------------------
    # load / restore
    # ------------------------------------------------------------------
    def load(self, checkpoint_id: str) -> Any:
        manifest = self.manifests.load(checkpoint_id)
        anchors = manifest.get("anchors", {})
        cache: dict[str, bytes] = {}
        restored: dict[str, torch.Tensor] = {}
        for name, content_hash in manifest.get("tensors", {}).items():
            raw = self._materialize(content_hash, anchors, cache)
            a = anchors[content_hash]
            restored[name] = tensor_from_bytes(raw, a["dtype"], a["shape"])
        structure = manifest.get("structure")
        if structure is not None:
            return decode_structure(structure, restored)
        return restored

    def _materialize(
        self,
        content_hash: str,
        anchors: dict[str, dict],
        cache: dict[str, bytes],
        stack: set[str] | None = None,
    ) -> bytes:
        if content_hash in cache:
            return cache[content_hash]
        if stack is None:
            stack = set()
        if content_hash in stack:
            raise IntegrityError(f"cyclic delta/ref chain at {content_hash}")
        stack.add(content_hash)

        a = anchors.get(content_hash)
        if a is None:
            raise IntegrityError(f"anchor missing from manifest: {content_hash}")
        encoded = self.pack_manager.read(a["pack_id"], a["offset"], a["length"])
        storage_type = a["storage_type"]
        try:
            decoded = decompress(encoded, a["codec"], raw_size=int(a["data_size"]))
            itemsize = dtype_element_size(a["dtype"])
            decoded = apply_inverse_transform(
                decoded, itemsize, a.get("transform", "none")
            )
        except Exception as exc:
            raise IntegrityError(
                f"cannot decode payload for {content_hash}: {exc}"
            ) from exc
        if storage_type == "FULL":
            raw = decoded
        elif storage_type == "DELTA":
            base_raw = self._materialize(a["base_hash"], anchors, cache, stack)
            if (
                self.config.verify_on_load
                and a.get("delta_hash")
                and hash_bytes(decoded) != a["delta_hash"]
            ):
                raise IntegrityError(f"delta hash mismatch for {content_hash}")
            raw = apply_xor_delta(base_raw, decoded)
        else:
            raise IntegrityError(f"unknown storage_type {storage_type!r} for {content_hash}")

        if self.config.verify_on_load and hash_bytes(raw) != content_hash:
            raise IntegrityError(f"content hash mismatch for {content_hash}")
        stack.discard(content_hash)
        cache[content_hash] = raw
        return raw

    # ------------------------------------------------------------------
    # training-facing wrapper API (model + optimizer + scheduler + scaler)
    # ------------------------------------------------------------------
    def save_checkpoint(
        self,
        checkpoint_id: str,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
        scaler: Any = None,
        step: int | None = None,
        parent: str | None = None,
        extra: Any = None,
    ) -> SaveStats:
        obj: dict[str, Any] = {}
        if model is not None:
            obj["model"] = model.state_dict()
        if optimizer is not None:
            obj["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            obj["scheduler"] = scheduler.state_dict()
        if scaler is not None:
            obj["scaler"] = scaler.state_dict()
        if extra is not None:
            obj["extra"] = extra
        if not obj:
            raise ValueError(
                "save_checkpoint needs at least one of model/optimizer/scheduler/scaler/extra"
            )
        return self.save(checkpoint_id, obj, step=step, parent=parent)

    def load_checkpoint(
        self,
        checkpoint_id: str,
        model: Any = None,
        optimizer: Any = None,
        scheduler: Any = None,
        scaler: Any = None,
        strict: bool = True,
    ) -> Any:
        state = self.load(checkpoint_id)
        if model is not None and "model" in state:
            model.load_state_dict(state["model"], strict=strict)
        if optimizer is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        return state

    # ------------------------------------------------------------------
    # delete / garbage collection / compaction
    # ------------------------------------------------------------------
    def delete(self, checkpoint_id: str) -> dict[str, Any]:
        if not self.manifests.exists(checkpoint_id):
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_id}")
        self.manifests.remove(checkpoint_id)
        self.index.remove_checkpoint(checkpoint_id)
        gc_stats = self.garbage_collect()
        return {
            "checkpoint_id": checkpoint_id,
            "removed_anchors": gc_stats["removed_anchors"],
            "remaining_checkpoints": self.manifests.list_ids(),
        }

    def garbage_collect(self) -> dict[str, int]:
        """Sweep anchor rows unreachable from committed manifests."""
        return _gc.garbage_collect(self)

    def compact(self) -> CompactionStats:
        """Rewrite live records into fresh packs and delete old/orphan packs."""
        return _gc.compact(self)

    # ------------------------------------------------------------------
    # info / lifecycle
    # ------------------------------------------------------------------
    def storage_info(self) -> dict[str, Any]:
        ids = self.manifests.list_ids()
        idx_stats = self.index.stats()
        pack_sizes = self.pack_manager.pack_sizes()

        logical_bytes = 0
        for cid in ids:
            m = self.manifests.load(cid)
            anchors = m.get("anchors", {})
            for h in m.get("tensors", {}).values():
                logical_bytes += int(anchors[h]["data_size"])

        root = self.root
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.name.endswith("-wal")
            and not p.name.endswith("-shm")
            and not p.name.startswith(".")
        ]
        return {
            "root": str(self.root),
            "checkpoints": ids,
            "checkpoint_count": len(ids),
            "unique_anchors": idx_stats["unique_anchors"],
            "full_records": idx_stats["full_records"],
            "delta_records": idx_stats["delta_records"],
            "logical_bytes": logical_bytes,
            "stored_bytes": idx_stats["stored_bytes"],
            "pack_count": len(pack_sizes),
            "pack_bytes": sum(pack_sizes.values()),
            "physical_file_count": len(files),
            "tensor_refs": idx_stats["tensor_refs"],
            "dedup_refs": max(0, idx_stats["tensor_refs"] - idx_stats["unique_anchors"]),
        }

    def close(self) -> None:
        self.pack_manager.close()
        self.index.close()
