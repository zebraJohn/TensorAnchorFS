import json

import pytest

from tensor_anchor_fs.index_manager import IndexManager
from tensor_anchor_fs.manifest import (
    AnchorRecord,
    ManifestCorruptedError,
    ManifestStore,
    compute_manifest_checksum,
)


def make_anchor(hash_="h1", storage_type="FULL", **kw):
    base = dict(
        content_hash=hash_,
        dtype="float32",
        shape=[4, 4],
        data_size=64,
        storage_type=storage_type,
        pack_id="pack_0001.dat",
        offset=0,
        length=40,
        codec="zstd",
        base_hash=None,
        delta_hash=None,
        chain_len=0,
    )
    base.update(kw)
    return AnchorRecord(**base)


def make_manifest(ckpt_id="ckpt_001", step=100, parent=None, hashes=("h1",), anchors=None, **kw):
    anchors = anchors or {h: make_anchor(h).to_dict() for h in hashes}
    m = {
        "format": 1,
        "checkpoint_id": ckpt_id,
        "step": step,
        "parent": parent,
        "create_time": "2026-12-21T00:00:00",
        "structure": None,
        "tensors": {f"layer{i}.weight": h for i, h in enumerate(hashes)},
        "anchors": anchors,
    }
    m.update(kw)
    return m


class TestManifestStore:
    def test_publish_load_roundtrip(self, tmp_path):
        store = ManifestStore(tmp_path / "checkpoints")
        m = make_manifest()
        path = store.publish(m)
        assert path.exists() and path.suffix == ".manifest"
        loaded = store.load("ckpt_001")
        assert loaded["checkpoint_id"] == "ckpt_001"
        assert loaded["step"] == 100
        assert loaded["tensors"] == m["tensors"]
        assert loaded["anchors"] == m["anchors"]
        assert loaded["checksum"] == compute_manifest_checksum(m)
        # no temp files left behind
        assert [p.name for p in path.parent.iterdir()] == ["ckpt_001.manifest"]

    def test_tampered_manifest_raises(self, tmp_path):
        store = ManifestStore(tmp_path / "checkpoints")
        path = store.publish(make_manifest())
        data = json.loads(path.read_text(encoding="utf-8"))
        data["tensors"]["layer0.weight"] = "evil_hash"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ManifestCorruptedError):
            store.load("ckpt_001")

    def test_corrupt_json_raises(self, tmp_path):
        store = ManifestStore(tmp_path / "checkpoints")
        store.publish(make_manifest())
        (tmp_path / "checkpoints" / "ckpt_001.manifest").write_text("{not json", encoding="utf-8")
        with pytest.raises(ManifestCorruptedError):
            store.load("ckpt_001")

    def test_failed_publish_keeps_old_manifest(self, tmp_path, monkeypatch):
        store = ManifestStore(tmp_path / "checkpoints")
        store.publish(make_manifest(step=1))
        real_replace = __import__("os").replace

        def boom(src, dst):
            raise OSError("simulated crash before rename")

        monkeypatch.setattr("os.replace", boom)
        with pytest.raises(OSError):
            store.publish(make_manifest(step=2))
        monkeypatch.setattr("os.replace", real_replace)
        assert store.load("ckpt_001")["step"] == 1
        assert [p.name for p in (tmp_path / "checkpoints").iterdir()] == ["ckpt_001.manifest"]

    def test_list_exists_remove(self, tmp_path):
        store = ManifestStore(tmp_path / "checkpoints")
        for cid in ("ckpt_002", "ckpt_001", "ckpt_010"):
            store.publish(make_manifest(ckpt_id=cid))
        assert store.list_ids() == ["ckpt_001", "ckpt_002", "ckpt_010"]
        assert store.exists("ckpt_001") and not store.exists("nope")
        store.remove("ckpt_002")
        assert store.list_ids() == ["ckpt_001", "ckpt_010"]
        store.remove("ckpt_002")  # idempotent
        with pytest.raises(FileNotFoundError):
            store.load("ckpt_002")

    @pytest.mark.parametrize("bad", ["", "../evil", "a/b", "a\\b", "..", ".hidden"])
    def test_invalid_checkpoint_id_rejected(self, tmp_path, bad):
        store = ManifestStore(tmp_path / "checkpoints")
        with pytest.raises(ValueError):
            store.publish(make_manifest(ckpt_id=bad))


class TestAnchorRecord:
    def test_dict_roundtrip(self):
        a = make_anchor(storage_type="DELTA", base_hash="base", delta_hash="dhash", chain_len=2)
        b = AnchorRecord.from_dict(a.to_dict())
        assert b == a
        assert b.shape == [4, 4]


class TestIndexManager:
    def test_upsert_and_query(self, tmp_path):
        idx = IndexManager(tmp_path / "index" / "tensor_index.db")
        m = make_manifest(hashes=("h1", "h2"))
        idx.upsert_checkpoint(m)
        cp = idx.list_checkpoints()
        assert [c["checkpoint_id"] for c in cp] == ["ckpt_001"]
        assert cp[0]["step"] == 100
        assert idx.checkpoint_ids() == ["ckpt_001"]
        assert idx.checkpoint_tensors("ckpt_001") == {"layer0.weight": "h1", "layer1.weight": "h2"}
        a = idx.get_anchor("h1")
        assert a == make_anchor("h1")
        assert idx.has_anchor("h2") and not idx.has_anchor("nope")
        assert idx.get_anchor("nope") is None
        idx.close()

    def test_upsert_replaces_existing_checkpoint(self, tmp_path):
        idx = IndexManager(tmp_path / "db.sqlite")
        idx.upsert_checkpoint(make_manifest(step=1, hashes=("h1",)))
        idx.upsert_checkpoint(make_manifest(step=2, hashes=("h2",)))
        assert idx.checkpoint_tensors("ckpt_001") == {"layer0.weight": "h2"}
        assert idx.list_checkpoints()[0]["step"] == 2
        idx.close()

    def test_delete_checkpoint_keeps_other_rows(self, tmp_path):
        idx = IndexManager(tmp_path / "db.sqlite")
        idx.upsert_checkpoint(make_manifest(ckpt_id="c1", hashes=("h1",)))
        idx.upsert_checkpoint(make_manifest(ckpt_id="c2", hashes=("h1", "h2")))
        idx.remove_checkpoint("c1")
        assert idx.checkpoint_ids() == ["c2"]
        assert idx.checkpoint_tensors("c1") == {}
        assert idx.has_anchor("h1") and idx.has_anchor("h2")
        idx.close()

    def test_rebuild_from_manifests_is_complete(self, tmp_path):
        store = ManifestStore(tmp_path / "checkpoints")
        m1 = make_manifest(ckpt_id="c1", step=1, hashes=("h1",))
        m2 = make_manifest(ckpt_id="c2", step=2, parent="c1", hashes=("h1", "h2"))
        store.publish(m1)
        store.publish(m2)

        idx = IndexManager(tmp_path / "index" / "tensor_index.db")
        idx.upsert_checkpoint(make_manifest(ckpt_id="stale", hashes=("hx",)))
        idx.rebuild([store.load("c1"), store.load("c2")])
        assert idx.checkpoint_ids() == ["c1", "c2"]
        assert not idx.has_anchor("hx")
        assert idx.checkpoint_tensors("c2") == {"layer0.weight": "h1", "layer1.weight": "h2"}
        assert idx.anchor_count() == 2
        idx.close()

    def test_rebuild_after_db_file_deleted(self, tmp_path):
        db = tmp_path / "tensor_index.db"
        idx = IndexManager(db)
        idx.upsert_checkpoint(make_manifest(hashes=("h1",)))
        idx.close()
        db.unlink()
        idx2 = IndexManager(db)
        assert idx2.checkpoint_ids() == []
        assert idx2.anchor_count() == 0
        idx2.rebuild([make_manifest(hashes=("h1",))])
        assert idx2.checkpoint_ids() == ["ckpt_001"]
        idx2.close()

    def test_sweep_unreachable_anchors(self, tmp_path):
        idx = IndexManager(tmp_path / "db.sqlite")
        idx.upsert_checkpoint(make_manifest(ckpt_id="c1", hashes=("h1", "h2")))
        removed = idx.sweep_anchors({"h1"})
        assert removed == 1
        assert idx.has_anchor("h1") and not idx.has_anchor("h2")
        idx.close()

    def test_uses_wal_mode(self, tmp_path):
        idx = IndexManager(tmp_path / "db.sqlite")
        assert idx.journal_mode().lower() == "wal"
        idx.close()

    def test_stats(self, tmp_path):
        idx = IndexManager(tmp_path / "db.sqlite")
        anchors = {
            "h1": make_anchor("h1", length=50).to_dict(),
            "h2": make_anchor("h2", storage_type="DELTA", length=10, base_hash="h1", chain_len=1).to_dict(),
        }
        idx.upsert_checkpoint(
            make_manifest(
                ckpt_id="c1",
                hashes=("h1", "h2"),
                anchors=anchors,
            )
        )
        stats = idx.stats()
        assert stats["unique_anchors"] == 2
        assert stats["full_records"] == 1 and stats["delta_records"] == 1
        assert stats["stored_bytes"] == 60
        assert stats["tensor_refs"] == 2
        idx.close()
