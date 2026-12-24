import sqlite3
import struct

import numpy as np
import pytest
import torch

from tensor_anchor_fs import Config, TensorAnchorFS
from tensor_anchor_fs.manifest import AnchorRecord
from tensor_anchor_fs.transforms import (
    apply_inverse_transform,
    apply_transform,
    byte_shuffle,
    byte_unshuffle,
)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def rand(seed=0, shape=(256, 256)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def perturb(t, eps=1e-4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (t + eps * torch.randn(t.shape, generator=g)).to(t.dtype)


def make_fs(tmp_path, **cfg_kw):
    defaults = dict(
        enable_delta=True,
        delta_alpha=0.7,
        max_delta_chain=5,
        pack_max_size=64 * 1024 * 1024,
        buffer_flush_size=32 * 1024 * 1024,
    )
    defaults.update(cfg_kw)
    return TensorAnchorFS(tmp_path / "store", config=Config(**defaults))


class TestByteShuffle:
    @pytest.mark.parametrize("itemsize", [1, 2, 4, 8])
    @pytest.mark.parametrize("n", [0, 1, 7, 4096])
    def test_roundtrip(self, itemsize, n):
        rng = np.random.default_rng(0)
        data = rng.integers(0, 256, n * itemsize, dtype=np.uint8).tobytes()
        sh = byte_shuffle(data, itemsize)
        assert len(sh) == len(data)
        assert byte_unshuffle(sh, itemsize) == data

    def test_shuffle_groups_byte_planes(self):
        vals = [0x3F000000 | i for i in range(8)]
        raw = b"".join(struct.pack(">I", v) for v in vals)
        sh = byte_shuffle(raw, 4)
        assert len(sh) == 32
        assert sh[:8] == b"\x3f" * 8  # most-significant byte plane is all 0x3f
        assert sh[24:32] == bytes(range(8))  # least-significant plane keeps variation
        assert byte_unshuffle(sh, 4) == raw

    def test_indivisible_length_returned_unchanged(self):
        data = b"abcde"  # 5 bytes is not a multiple of 4
        assert byte_shuffle(data, 4) == data
        assert byte_unshuffle(data, 4) == data

    def test_none_and_invalid_transform(self):
        data = b"abcd"
        assert apply_transform(data, 4, "none") == data
        assert apply_inverse_transform(data, 4, "none") == data
        assert apply_inverse_transform(
            apply_transform(data, 4, "byteshuffle"), 4, "byteshuffle"
        ) == data
        with pytest.raises(ValueError):
            apply_transform(data, 4, "bogus")
        with pytest.raises(ValueError):
            apply_inverse_transform(data, 4, "bogus")


class TestConfigTransforms:
    def test_defaults(self):
        c = Config()
        assert c.delta_transform == "byteshuffle"
        assert c.full_transform == "none"

    def test_anchor_from_dict_without_transform_defaults_none(self):
        old = {
            "content_hash": "h",
            "dtype": "float32",
            "shape": [2],
            "data_size": 8,
            "storage_type": "FULL",
            "pack_id": "pack_0001.dat",
            "offset": 0,
            "length": 4,
            "codec": "zstd",
            "base_hash": None,
            "delta_hash": None,
            "chain_len": 0,
        }
        rec = AnchorRecord.from_dict(old)
        assert rec.transform == "none"


class TestEngineTransforms:
    def test_delta_uses_byteshuffle_and_restores_exactly(self, tmp_path):
        fs = make_fs(tmp_path)
        base = rand()
        target = perturb(base)
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": target})
        assert s2.delta_count == 1
        m2 = fs.manifests.load("c2")
        a2 = m2["anchors"][m2["tensors"]["w"]]
        assert a2["storage_type"] == "DELTA"
        assert a2["transform"] == "byteshuffle"
        rec = fs.index.get_anchor(a2["content_hash"])
        assert rec is not None and rec.transform == "byteshuffle"
        assert bits_equal(fs.load("c2")["w"], target)
        assert bits_equal(fs.load("c1")["w"], base)
        fs.close()

    def test_delta_transform_none_is_supported(self, tmp_path):
        fs = make_fs(tmp_path, delta_transform="none")
        base = rand()
        target = perturb(base)
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": target})
        assert s2.delta_count == 1
        a2 = fs.manifests.load("c2")["anchors"]
        a2 = a2[fs.manifests.load("c2")["tensors"]["w"]]
        assert a2["transform"] == "none"
        assert bits_equal(fs.load("c2")["w"], target)
        fs.close()

    def test_full_transform_byteshuffle(self, tmp_path):
        fs = make_fs(tmp_path, enable_delta=False, full_transform="byteshuffle")
        state = {
            "f32": rand(1, (64, 64)),
            "bf16": rand(2, (64, 64)).to(torch.bfloat16),
            "i64": torch.randint(-1000, 1000, (32,), dtype=torch.int64),
            "i1": torch.tensor([True, False, True]),
        }
        fs.save("c1", state)
        m = fs.manifests.load("c1")
        for h in m["tensors"].values():
            assert m["anchors"][h]["storage_type"] == "FULL"
            assert m["anchors"][h]["transform"] == "byteshuffle"
        loaded = fs.load("c1")
        for k, t in state.items():
            assert bits_equal(loaded[k], t), k
        fs.close()

    def test_delta_byteshuffle_various_dtypes_restore_bit_exact(self, tmp_path):
        fs = make_fs(tmp_path)
        base = {
            "f32": rand(1, (128, 128)),
            "bf16": rand(2, (128, 128)).to(torch.bfloat16),
            "f16": rand(3, (128, 128)).to(torch.float16),
            "i64": torch.randint(-1000, 1000, (1024,), dtype=torch.int64),
            "i1": torch.tensor([True, False] * 100),
        }
        target = {
            "f32": perturb(base["f32"], 1e-4, seed=11),
            "bf16": (base["bf16"].float() + 0.01 * rand(12, (128, 128))).to(torch.bfloat16),
            "f16": (base["f16"].float() + 0.01 * rand(13, (128, 128))).to(torch.float16),
            "i64": base["i64"] + torch.randint(0, 3, (1024,), dtype=torch.int64),
            "i1": torch.tensor([False, True] * 100),
        }
        fs.save("c1", base)
        fs.save("c2", target)
        loaded = fs.load("c2")
        for k, t in target.items():
            assert bits_equal(loaded[k], t), k
        fs.close()

    def test_index_migrates_old_schema_without_transform_column(self, tmp_path):
        db_path = tmp_path / "old.db"
        conn = sqlite3.connect(str(db_path))
        conn.executescript(
            """
            CREATE TABLE tensor_anchor (
                content_hash TEXT PRIMARY KEY,
                dtype TEXT NOT NULL,
                shape TEXT NOT NULL,
                data_size INTEGER NOT NULL,
                storage_type TEXT NOT NULL,
                pack_id TEXT NOT NULL,
                offset INTEGER NOT NULL,
                length INTEGER NOT NULL,
                codec TEXT NOT NULL,
                base_hash TEXT,
                delta_hash TEXT,
                chain_len INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE checkpoint (
                checkpoint_id TEXT PRIMARY KEY,
                step INTEGER,
                parent_id TEXT,
                manifest_path TEXT,
                create_time TEXT
            );
            CREATE TABLE checkpoint_tensor (
                checkpoint_id TEXT NOT NULL,
                tensor_name TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                PRIMARY KEY (checkpoint_id, tensor_name)
            );
            """
        )
        conn.commit()
        conn.close()

        from tensor_anchor_fs.index_manager import IndexManager

        idx = IndexManager(db_path)
        rec = AnchorRecord(
            content_hash="h1", dtype="float32", shape=[4], data_size=16,
            storage_type="FULL", pack_id="pack_0001.dat", offset=0, length=8,
            codec="zstd", transform="byteshuffle",
        )
        manifest = {
            "checkpoint_id": "c1",
            "step": 1,
            "parent": None,
            "create_time": "t",
            "tensors": {"w": "h1"},
            "anchors": {"h1": rec.to_dict()},
        }
        idx.upsert_checkpoint(manifest)
        got = idx.get_anchor("h1")
        assert got is not None and got.transform == "byteshuffle"
        idx.close()
