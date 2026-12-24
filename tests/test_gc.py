import pytest
import torch

from tensor_anchor_fs.config import Config
from tensor_anchor_fs.engine import TensorAnchorFS


def bits_equal(a, b):
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    )


def rand(seed=0, shape=(64, 64)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def make_fs(tmp_path, **cfg_kw):
    defaults = dict(
        enable_delta=True,
        max_delta_chain=5,
        pack_max_size=1024 * 1024,
        buffer_flush_size=256 * 1024,
    )
    defaults.update(cfg_kw)
    return TensorAnchorFS(tmp_path / "store", config=Config(**defaults))


def pack_bytes(fs):
    return sum(p.stat().st_size for p in fs.pack_manager.list_packs())


class TestDelete:
    def test_delete_checkpoint_and_shared_anchors(self, tmp_path):
        fs = make_fs(tmp_path)
        a, b, c = rand(1), rand(2), rand(3)
        fs.save("c1", {"a": a, "b": b})
        fs.save("c2", {"a": a, "c": c})
        result = fs.delete("c1")
        assert result["checkpoint_id"] == "c1"
        assert result["remaining_checkpoints"] == ["c2"]
        assert not fs.manifests.exists("c1")
        with pytest.raises(FileNotFoundError):
            fs.load("c1")
        # shared anchor 'a' stays live (via c2), dead anchor 'b' swept from index
        m2 = fs.manifests.load("c2")
        assert fs.index.has_anchor(m2["tensors"]["a"])
        assert fs.index.has_anchor(m2["tensors"]["c"])
        assert fs.index.anchor_count() == 2  # 'a' and 'c' only
        loaded = fs.load("c2")
        assert bits_equal(loaded["a"], a) and bits_equal(loaded["c"], c)
        fs.close()

    def test_delete_missing_raises(self, tmp_path):
        fs = make_fs(tmp_path)
        with pytest.raises(FileNotFoundError):
            fs.delete("nope")
        fs.close()

    def test_delete_base_checkpoint_keeps_delta_checkpoint_working(self, tmp_path):
        fs = make_fs(tmp_path)
        base = rand(1, (128, 128))
        target = base + 1e-4 * rand(2, (128, 128))
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": target})
        assert s2.delta_count == 1
        fs.delete("c1")
        # c2's manifest embeds its base chain anchors; base anchor must stay live
        loaded = fs.load("c2")
        assert bits_equal(loaded["w"], target)
        m2 = fs.manifests.load("c2")
        assert all(h in fs.index.anchor_hashes() for h in m2["anchors"])
        fs.close()

    def test_delete_all_removes_all_anchors(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"a": rand(1)})
        fs.save("c2", {"b": rand(2)})
        fs.delete("c1")
        fs.delete("c2")
        assert fs.index.anchor_count() == 0
        assert fs.manifests.list_ids() == []
        assert fs.garbage_collect()["removed_anchors"] == 0
        fs.close()


class TestCompaction:
    def test_compact_reclaims_dead_space(self, tmp_path):
        fs = make_fs(tmp_path)
        a, b, c = rand(1, (256, 256)), rand(2, (256, 256)), rand(3, (256, 256))
        fs.save("c1", {"a": a, "b": b})
        fs.save("c2", {"a": a, "c": c})
        fs.delete("c1")  # 'b' dead, 'a' & 'c' live
        before = pack_bytes(fs)
        stats = fs.compact()
        after = pack_bytes(fs)
        assert stats.records_moved == 2
        assert stats.bytes_before == before
        assert stats.bytes_after == after < before
        assert stats.packs_after <= stats.packs_before
        assert fs.pack_manager.list_packs() and all(
            not p.name.endswith("_0001.dat") or p.stat().st_size <= before
            for p in fs.pack_manager.list_packs()
        )
        loaded = fs.load("c2")
        assert bits_equal(loaded["a"], a) and bits_equal(loaded["c"], c)
        # manifest checksum valid after republish, index rebuilt
        m2 = fs.manifests.load("c2")
        assert set(m2["anchors"]) == set(fs.index.anchor_hashes())
        fs.close()

    def test_compact_preserves_delta_chains(self, tmp_path):
        fs = make_fs(tmp_path)
        base = rand(1, (128, 128))
        t2 = base + 1e-4 * rand(2, (128, 128))
        t3 = t2 + 1e-4 * rand(3, (128, 128))
        fs.save("c1", {"w": base})
        fs.save("c2", {"w": t2})
        fs.save("c3", {"w": t3})
        m3_before = fs.manifests.load("c3")
        stats = fs.compact()
        assert stats.records_moved == 3
        for cid, expected in {"c1": base, "c2": t2, "c3": t3}.items():
            assert bits_equal(fs.load(cid)["w"], expected)
        m3_after = fs.manifests.load("c3")
        assert m3_after["anchors"][m3_after["tensors"]["w"]]["storage_type"] == "DELTA"
        assert (
            m3_after["anchors"][m3_after["tensors"]["w"]]["base_hash"]
            == m3_before["anchors"][m3_before["tensors"]["w"]]["base_hash"]
        )
        # old packs were removed: every manifest anchor points at an existing pack
        existing = {p.name for p in fs.pack_manager.list_packs()}
        for a in m3_after["anchors"].values():
            assert a["pack_id"] in existing
        fs.close()

    def test_compact_removes_all_packs_when_nothing_live(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"a": rand(1)})
        fs.delete("c1")
        stats = fs.compact()
        assert stats.records_moved == 0
        assert stats.bytes_after == 0
        assert fs.pack_manager.list_packs() == []
        # saving still works after everything was removed
        fs.save("c2", {"a": rand(9)})
        assert bits_equal(fs.load("c2")["a"], rand(9))
        fs.close()

    def test_compact_removes_orphan_tail_bytes(self, tmp_path):
        fs = make_fs(tmp_path)
        t = rand(1, (128, 128))
        fs.save("c1", {"w": t})
        # simulate uncommitted crash residue appended to the pack
        last_pack = fs.pack_manager.list_packs()[-1]
        with open(last_pack, "ab") as f:
            f.write(b"\xDE\xAD\xBE\xEF" * 1024)
        fs.close()
        fs2 = make_fs(tmp_path)
        before = pack_bytes(fs2)
        assert before > 4096
        fs2.compact()
        after = pack_bytes(fs2)
        assert after < before
        assert bits_equal(fs2.load("c1")["w"], t)
        fs2.close()

    def test_failed_compact_leaves_checkpoints_restorable(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        a, b = rand(1, (128, 128)), rand(2, (128, 128))
        fs.save("c1", {"a": a})
        fs.save("c2", {"b": b})
        real_publish = fs.manifests.publish
        calls = {"n": 0}

        def flaky_publish(m):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated crash during compaction publish")
            return real_publish(m)

        monkeypatch.setattr(fs.manifests, "publish", flaky_publish)
        with pytest.raises(OSError):
            fs.compact()
        monkeypatch.setattr(fs.manifests, "publish", real_publish)

        # both checkpoints still load (old packs kept until all manifests published)
        assert bits_equal(fs.load("c1")["a"], a)
        assert bits_equal(fs.load("c2")["b"], b)
        # a subsequent compact recovers and cleans up unreferenced packs
        stats = fs.compact()
        assert stats.records_moved == 2
        assert bits_equal(fs.load("c1")["a"], a)
        assert bits_equal(fs.load("c2")["b"], b)
        live = {p.name for p in fs.pack_manager.list_packs()}
        for cid in fs.manifests.list_ids():
            for anc in fs.manifests.load(cid)["anchors"].values():
                assert anc["pack_id"] in live
        fs.close()

    def test_compact_with_dedup_disabled_duplicate_records(self, tmp_path):
        fs = make_fs(tmp_path, enable_dedup=False, enable_delta=False)
        t = rand(1, (128, 128))
        fs.save("c1", {"w": t})
        fs.save("c2", {"w": t})
        size_before = pack_bytes(fs)
        fs.compact()
        assert bits_equal(fs.load("c1")["w"], t)
        assert bits_equal(fs.load("c2")["w"], t)
        assert pack_bytes(fs) <= size_before
        fs.close()


class TestStorageInfoAfterGc:
    def test_storage_info_consistent_after_delete_compact(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"a": rand(1, (128, 128))})
        fs.save("c2", {"a": rand(1, (128, 128)), "b": rand(2, (128, 128))})
        fs.delete("c1")
        fs.compact()
        info = fs.storage_info()
        assert info["checkpoint_count"] == 1
        assert info["unique_anchors"] == 2
        assert info["logical_bytes"] == 2 * 128 * 128 * 4
        assert info["pack_bytes"] > 0
        fs.close()
