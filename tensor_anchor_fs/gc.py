"""Garbage collection and Packfile compaction (space reclamation).

Manifests are the source of truth. An anchor is live if it appears in the
``anchors`` map of at least one committed manifest (each manifest embeds its
complete DELTA base closure). Anything else is garbage. Because packfiles are
append-only, dead bytes are reclaimed by compaction: live records are copied
into fresh packs, all manifests are atomically republished with the new
locations, the derived index is rebuilt, and only then are unreferenced old
packs deleted.
"""

from __future__ import annotations

from dataclasses import dataclass

from .packfile import PackfileManager


@dataclass
class CompactionStats:
    records_moved: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    packs_before: int = 0
    packs_after: int = 0


def garbage_collect(engine) -> dict:
    """Sweep anchors unreachable from any committed manifest."""
    ids = engine.manifests.list_ids()
    live: set[str] = set()
    for cid in ids:
        live.update(engine.manifests.load(cid).get("anchors", {}).keys())
    removed = engine.index.sweep_anchors(live)
    return {"live_anchors": len(live), "removed_anchors": removed}


def compact(engine) -> CompactionStats:
    ids = engine.manifests.list_ids()
    manifests = {cid: engine.manifests.load(cid) for cid in ids}

    old_manager = engine.pack_manager
    packs_dir = old_manager.packs_dir
    cfg = engine.config
    sizes_before = old_manager.pack_sizes()
    bytes_before = sum(sizes_before.values())
    packs_before = len(sizes_before)

    # Distinct physical records referenced by manifests. Note: records are
    # keyed by their physical location, not content hash, so duplicate records
    # (e.g. dedup disabled) are each preserved.
    record_keys = sorted(
        {
            (a["pack_id"], a["offset"], a["length"])
            for m in manifests.values()
            for a in m.get("anchors", {}).values()
        }
    )

    new_manager = PackfileManager(
        packs_dir, cfg, per_tensor=not cfg.enable_aggregation, start_new_pack=True
    )
    new_manifests: list[dict] = []
    try:
        moved: dict[tuple[str, int, int], tuple[str, int, int]] = {}
        for pack_id, offset, length in record_keys:
            payload = old_manager.read(pack_id, offset, length)
            moved[(pack_id, offset, length)] = new_manager.append(payload)
        if record_keys:
            new_manager.sync()

        # Republish manifests with new locations. Old packs remain on disk
        # until every manifest has been published, so a crash mid-way leaves
        # every checkpoint restorable.
        for cid in ids:
            m = dict(manifests[cid])
            new_anchors = {}
            for h, a in m.get("anchors", {}).items():
                a2 = dict(a)
                a2["pack_id"], a2["offset"], a2["length"] = moved[
                    (a["pack_id"], a["offset"], a["length"])
                ]
                new_anchors[h] = a2
            m["anchors"] = new_anchors
            engine.manifests.publish(m)
            new_manifests.append(engine.manifests.load(cid))
    finally:
        new_manager.close()

    # Derived index is rebuilt from the republished manifests.
    engine.index.rebuild(new_manifests)

    live_packs = {
        a["pack_id"] for m in new_manifests for a in m.get("anchors", {}).values()
    }
    old_manager.close()
    for p in sorted(packs_dir.iterdir()):
        if (
            p.is_file()
            and p.name.startswith("pack_")
            and p.name.endswith(".dat")
            and p.name not in live_packs
        ):
            p.unlink()

    engine.pack_manager = PackfileManager(
        packs_dir, cfg, per_tensor=not cfg.enable_aggregation
    )
    remaining = engine.pack_manager.pack_sizes()
    return CompactionStats(
        records_moved=len(record_keys),
        bytes_before=bytes_before,
        bytes_after=sum(remaining.values()),
        packs_before=packs_before,
        packs_after=len(remaining),
    )
