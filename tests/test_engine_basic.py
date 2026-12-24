import json
from pathlib import Path

import pytest
import torch

from tensor_anchor_fs.config import Config
from tensor_anchor_fs.engine import TensorAnchorFS


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def make_state(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "layer1.weight": torch.randn(64, 32, generator=g),
        "layer1.bias": torch.randn(32, generator=g),
        "layer2.weight": torch.randn(32, 16, generator=g).to(torch.bfloat16),
        "layer2.bias": torch.zeros(16, dtype=torch.float16),
        "step_tensor": torch.tensor(5, dtype=torch.int64),
    }


def make_fs(tmp_path, **cfg_kw):
    defaults = dict(
        enable_delta=False,
        pack_max_size=10 * 1024 * 1024,
        buffer_flush_size=1024 * 1024,
    )
    defaults.update(cfg_kw)
    return TensorAnchorFS(tmp_path / "store", config=Config(**defaults))


class TestSaveLoad:
    def test_roundtrip_flat_state_dict(self, tmp_path):
        fs = make_fs(tmp_path)
        state = make_state()
        stats = fs.save("ckpt_001", state, step=100)
        assert stats.checkpoint_id == "ckpt_001"
        assert stats.tensor_count == len(state)
        assert stats.ref_count == 0
        assert stats.written_records == len(state)

        loaded = fs.load("ckpt_001")
        assert set(loaded) == set(state)
        for name, t in state.items():
            assert bits_equal(loaded[name], t), name
        fs.close()

    def test_save_is_snapshot_not_reference(self, tmp_path):
        fs = make_fs(tmp_path)
        t = torch.arange(100, dtype=torch.float32)
        fs.save("c1", {"t": t})
        t.add_(1000)  # mutate after save
        loaded = fs.load("c1")
        assert torch.equal(loaded["t"], torch.arange(100, dtype=torch.float32))
        fs.close()

    def test_load_missing_checkpoint_raises(self, tmp_path):
        fs = make_fs(tmp_path)
        with pytest.raises(FileNotFoundError):
            fs.load("nope")
        fs.close()

    def test_duplicate_checkpoint_id_raises(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"t": torch.ones(4)})
        with pytest.raises(FileExistsError):
            fs.save("c1", {"t": torch.zeros(4)})
        assert torch.equal(fs.load("c1")["t"], torch.ones(4))
        fs.close()

    def test_manifest_and_storage_layout(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("ckpt_001", make_state(), step=100)
        root = tmp_path / "store"
        assert (root / "checkpoints" / "ckpt_001.manifest").is_file()
        assert (root / "packs").is_dir() and list((root / "packs").iterdir())
        assert (root / "index" / "tensor_index.db").is_file()
        assert (root / "config.json").is_file()
        m = json.loads((root / "checkpoints" / "ckpt_001.manifest").read_text(encoding="utf-8"))
        assert m["checkpoint_id"] == "ckpt_001" and m["step"] == 100
        assert set(m["tensors"]) == set(make_state())
        for h in m["tensors"].values():
            assert h in m["anchors"]
            assert m["anchors"][h]["storage_type"] == "FULL"
        fs.close()

    def test_nested_structure_roundtrip(self, tmp_path):
        fs = make_fs(tmp_path)
        g = torch.Generator().manual_seed(3)
        obj = {
            "model": {"w": torch.randn(8, 8, generator=g), "b": torch.randn(8, generator=g)},
            "optimizer": {
                "state": {0: {"step": 12, "exp_avg": torch.randn(8, 8, generator=g)}},
                "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999), "params": [0]}],
            },
        }
        fs.save("nested", obj)
        loaded = fs.load("nested")
        assert loaded["optimizer"]["state"][0]["step"] == 12
        assert loaded["optimizer"]["param_groups"][0]["betas"] == (0.9, 0.999)
        assert bits_equal(loaded["model"]["w"], obj["model"]["w"])
        assert bits_equal(loaded["optimizer"]["state"][0]["exp_avg"], obj["optimizer"]["state"][0]["exp_avg"])
        fs.close()

    def test_unsupported_leaf_raises_type_error(self, tmp_path):
        fs = make_fs(tmp_path)
        with pytest.raises(TypeError):
            fs.save("bad", {"model": {"x": torch.ones(2)}, "obj": object()})
        assert not fs.manifests.exists("bad")
        fs.close()

    def test_invalid_checkpoint_id_rejected(self, tmp_path):
        fs = make_fs(tmp_path)
        with pytest.raises(ValueError):
            fs.save("../evil", {"t": torch.ones(2)})
        fs.close()


class TestDedupRef:
    def test_cross_checkpoint_ref(self, tmp_path):
        fs = make_fs(tmp_path)
        state = make_state()
        fs.save("c1", state, step=1)
        pack_bytes_after_1 = sum(p.stat().st_size for p in (tmp_path / "store" / "packs").iterdir())

        changed = dict(state)
        changed["layer2.weight"] = state["layer2.weight"].float().add(1.0).to(torch.bfloat16)
        stats = fs.save("c2", changed, step=2)
        assert stats.ref_count == len(state) - 1
        assert stats.written_records == 1
        assert stats.full_count == 1

        m2 = fs.manifests.load("c2")
        # c2 is self-contained: unchanged anchors are embedded in its manifest
        unchanged = [n for n in state if n != "layer2.weight"]
        for name in unchanged:
            h = m2["tensors"][name]
            assert h in m2["anchors"]
        # logical dedup worked: only the changed tensor hit the packfile again
        pack_bytes_after_2 = sum(p.stat().st_size for p in (tmp_path / "store" / "packs").iterdir())
        delta_bytes = pack_bytes_after_2 - pack_bytes_after_1
        changed_anchor = m2["anchors"][m2["tensors"]["layer2.weight"]]
        assert delta_bytes == changed_anchor["length"]

        loaded2 = fs.load("c2")
        for name in unchanged:
            assert bits_equal(loaded2[name], state[name])
        assert bits_equal(loaded2["layer2.weight"], changed["layer2.weight"])
        # old checkpoint still restores independently
        loaded1 = fs.load("c1")
        for name in state:
            assert bits_equal(loaded1[name], state[name])
        fs.close()

    def test_duplicate_content_within_one_checkpoint(self, tmp_path):
        fs = make_fs(tmp_path)
        t = torch.randn(10, 10)
        stats = fs.save("c1", {"a": t, "b": t.clone(), "c": torch.randn(10, 10)})
        assert stats.tensor_count == 3
        assert stats.written_records == 2
        assert stats.ref_count == 1
        loaded = fs.load("c1")
        assert bits_equal(loaded["a"], loaded["b"])
        assert bits_equal(loaded["a"], t)
        fs.close()

    def test_dedup_disabled_rewrites_full_record(self, tmp_path):
        fs = make_fs(tmp_path, enable_dedup=False)
        state = make_state()
        s1 = fs.save("c1", state)
        assert s1.ref_count == 0 and s1.written_records == len(state)
        size1 = sum(p.stat().st_size for p in (tmp_path / "store" / "packs").iterdir())
        s2 = fs.save("c2", state)
        assert s2.ref_count == 0 and s2.written_records == len(state)
        size2 = sum(p.stat().st_size for p in (tmp_path / "store" / "packs").iterdir())
        assert size2 > size1
        for cid in ("c1", "c2"):
            loaded = fs.load(cid)
            for name in state:
                assert bits_equal(loaded[name], state[name])
        fs.close()

    def test_parent_auto_and_explicit(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"a": torch.ones(2)}, step=1)
        fs.save("c2", {"a": torch.zeros(2)}, step=2)
        fs.save("c3", {"a": torch.zeros(2)}, step=3, parent="c1")
        assert fs.manifests.load("c1")["parent"] is None
        assert fs.manifests.load("c2")["parent"] == "c1"
        assert fs.manifests.load("c3")["parent"] == "c1"
        with pytest.raises(FileNotFoundError):
            fs.save("c4", {"a": torch.zeros(2)}, parent="missing")
        fs.close()


class TestIndexDerived:
    def test_index_rebuilt_when_db_deleted(self, tmp_path):
        fs = make_fs(tmp_path)
        state = make_state()
        fs.save("c1", state)
        fs.save("c2", dict(state))
        fs.close()
        db = tmp_path / "store" / "index" / "tensor_index.db"
        for p in (tmp_path / "store" / "index").iterdir():
            p.unlink()
        fs2 = make_fs(tmp_path)
        assert fs2.index.checkpoint_ids() == ["c1", "c2"]
        assert fs2.index.anchor_count() == len(state)
        assert bits_equal(fs2.load("c1")["layer1.weight"], state["layer1.weight"])
        fs2.close()

    def test_index_rebuilt_when_stale(self, tmp_path):
        fs = make_fs(tmp_path)
        fs.save("c1", {"a": torch.ones(3)})
        fs.save("c2", {"a": torch.zeros(3)})
        fs.close()
        fs2 = make_fs(tmp_path)
        fs2.index.remove_checkpoint("c2")
        fs2.close()
        fs3 = make_fs(tmp_path)
        assert fs3.index.checkpoint_ids() == ["c1", "c2"]
        fs3.close()


class TestStorageInfo:
    def test_storage_info(self, tmp_path):
        fs = make_fs(tmp_path)
        state = make_state()
        fs.save("c1", state, step=1)
        fs.save("c2", dict(state), step=2)  # all REF
        info = fs.storage_info()
        assert info["root"] == str((tmp_path / "store").resolve()) or info["root"] == str(tmp_path / "store")
        assert info["checkpoint_count"] == 2
        assert info["checkpoints"] == ["c1", "c2"]
        assert info["unique_anchors"] == len(state)
        assert info["full_records"] == len(state)
        assert info["delta_records"] == 0
        assert info["pack_count"] >= 1
        assert info["pack_bytes"] > 0
        assert info["physical_file_count"] >= 1 + 2 + 1  # packs + manifests + index
        assert info["logical_bytes"] == 2 * sum(t.numel() * t.element_size() for t in state.values())
        assert info["tensor_refs"] == 2 * len(state)
        assert info["dedup_refs"] == len(state)
        fs.close()
