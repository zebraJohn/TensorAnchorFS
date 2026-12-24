import pytest
import torch

from tensor_anchor_fs.config import Config
from tensor_anchor_fs.engine import IntegrityError, TensorAnchorFS


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def make_base(seed=0, shape=(256, 256)):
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


def anchor_of(fs, ckpt, name):
    m = fs.manifests.load(ckpt)
    return m["anchors"][m["tensors"][name]]


class TestDeltaDecision:
    def test_delta_chosen_for_small_change(self, tmp_path):
        fs = make_fs(tmp_path)
        base = make_base()
        target = perturb(base, 1e-4)
        s1 = fs.save("c1", {"w": base})
        assert s1.full_count == 1 and s1.delta_count == 0
        s2 = fs.save("c2", {"w": target})
        assert s2.delta_count == 1 and s2.full_count == 0
        assert s2.written_bytes < s1.written_bytes
        a2 = anchor_of(fs, "c2", "w")
        assert a2["storage_type"] == "DELTA"
        assert a2["base_hash"] == anchor_of(fs, "c1", "w")["content_hash"]
        assert a2["delta_hash"] is not None
        assert a2["chain_len"] == 1
        loaded = fs.load("c2")
        assert bits_equal(loaded["w"], target)
        assert bits_equal(fs.load("c1")["w"], base)
        fs.close()

    def test_full_chosen_for_large_change(self, tmp_path):
        fs = make_fs(tmp_path)
        base = make_base(seed=0)
        other = make_base(seed=99)
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": other})
        assert s2.full_count == 1 and s2.delta_count == 0
        assert anchor_of(fs, "c2", "w")["storage_type"] == "FULL"
        assert bits_equal(fs.load("c2")["w"], other)
        fs.close()

    def test_delta_alpha_threshold(self, tmp_path):
        base = make_base()
        target = perturb(base)
        fs = make_fs(tmp_path / "a", delta_alpha=0.1)
        fs.save("c1", {"w": base})
        assert fs.save("c2", {"w": target}).delta_count == 0
        fs.close()

        fs = make_fs(tmp_path / "b", delta_alpha=0.95)
        fs.save("c1", {"w": base})
        assert fs.save("c2", {"w": target}).delta_count == 1
        fs.close()

    def test_delta_disabled(self, tmp_path):
        fs = make_fs(tmp_path, enable_delta=False)
        base = make_base()
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": perturb(base)})
        assert s2.delta_count == 0 and s2.full_count == 1
        fs.close()

    def test_codec_none_never_uses_delta(self, tmp_path):
        fs = make_fs(tmp_path, codec="none")
        base = make_base()
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": perturb(base)})
        assert s2.delta_count == 0 and s2.full_count == 1
        assert anchor_of(fs, "c2", "w")["codec"] == "none"
        assert bits_equal(fs.load("c2")["w"], perturb(base))
        fs.close()

    def test_shape_or_dtype_change_falls_back_to_full(self, tmp_path):
        fs = make_fs(tmp_path)
        g = torch.Generator().manual_seed(5)
        base = make_base(shape=(256, 256))
        fs.save("c1", {"w": base})
        reshaped = (base + 1e-4 * torch.randn(base.shape, generator=g)).reshape(128, 512)
        s2 = fs.save("c2", {"w": reshaped})
        assert s2.full_count == 1 and s2.delta_count == 0
        fp16 = (base + 2e-4 * torch.randn(base.shape, generator=g)).reshape(128, 512).half()
        s3 = fs.save("c3", {"w": fp16})
        assert s3.full_count == 1 and s3.delta_count == 0
        assert bits_equal(fs.load("c3")["w"], fp16)
        assert bits_equal(fs.load("c2")["w"], reshaped)
        fs.close()

    def test_new_tensor_name_is_full(self, tmp_path):
        fs = make_fs(tmp_path)
        base = make_base()
        fs.save("c1", {"a": base})
        s2 = fs.save("c2", {"a": base, "b": perturb(base)})
        assert s2.ref_count == 1 and s2.full_count == 1 and s2.delta_count == 0
        fs.close()


class TestDeltaChain:
    def test_chain_limit_forces_full_snapshot(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=2)
        t = make_base()
        states = [t]
        fs.save("c1", {"w": t})
        for i in range(2, 5):
            t = perturb(t, 1e-4, seed=i)
            states.append(t)
            fs.save(f"c{i}", {"w": t})

        kinds = [anchor_of(fs, f"c{i}", "w")["storage_type"] for i in range(1, 5)]
        chains = [anchor_of(fs, f"c{i}", "w")["chain_len"] for i in range(1, 5)]
        assert kinds == ["FULL", "DELTA", "DELTA", "FULL"]
        assert chains == [0, 1, 2, 0]

        for i in range(1, 5):
            assert bits_equal(fs.load(f"c{i}")["w"], states[i - 1])
        fs.close()

    def test_chain_length_is_per_tensor(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=2)
        a, b = make_base(seed=1), make_base(seed=2)
        fs.save("c1", {"a": a, "b": b})
        a1 = perturb(a, seed=10)
        fs.save("c2", {"a": a1, "b": b})
        a2 = perturb(a1, seed=11)
        fs.save("c3", {"a": a2, "b": b})
        a3 = perturb(a2, seed=12)
        b1 = perturb(b, seed=13)
        s4 = fs.save("c4", {"a": a3, "b": b1})

        # a: chain c2=1, c3=2, c4 would be 3 > K -> FULL
        assert anchor_of(fs, "c4", "a")["storage_type"] == "FULL"
        # b was unchanged since c1 (chain_len 0), so c4 is only its 1st delta hop
        b_anchor = anchor_of(fs, "c4", "b")
        assert b_anchor["storage_type"] == "DELTA"
        assert b_anchor["chain_len"] == 1
        assert s4.ref_count == 0 and s4.delta_count == 1 and s4.full_count == 1
        for cid, (ea, eb) in {
            "c1": (a, b),
            "c2": (a1, b),
            "c3": (a2, b),
            "c4": (a3, b1),
        }.items():
            loaded = fs.load(cid)
            assert bits_equal(loaded["a"], ea) and bits_equal(loaded["b"], eb)
        fs.close()

    def test_delta_chain_manifest_is_self_contained(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=5)
        t = make_base()
        fs.save("c1", {"w": t})
        t2 = perturb(t, seed=2)
        fs.save("c2", {"w": t2})
        t3 = perturb(t2, seed=3)
        fs.save("c3", {"w": t3})
        m3 = fs.manifests.load("c3")
        a3 = m3["anchors"][m3["tensors"]["w"]]
        a2 = m3["anchors"][a3["base_hash"]]
        a1 = m3["anchors"][a2["base_hash"]]
        assert a3["storage_type"] == "DELTA" and a3["chain_len"] == 2
        assert a2["storage_type"] == "DELTA" and a2["chain_len"] == 1
        assert a1["storage_type"] == "FULL" and a1["chain_len"] == 0

        # c3 still restores standalone even if older manifests disappear
        for old in ("c1", "c2"):
            fs.manifests.remove(old)
        assert bits_equal(fs.load("c3")["w"], t3)
        fs.close()

    def test_special_values_bit_exact_through_engine(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=5)
        g = torch.Generator().manual_seed(7)
        base = torch.randn(1024, generator=g)
        target = perturb(base, 1e-4, seed=8)
        specials = {
            0: 0.0,
            1: -0.0,
            2: float("inf"),
            3: float("-inf"),
            4: float("nan"),
            5: 1e-40,
            6: -1e-40,
            7: float(torch.finfo(torch.float32).max),
            8: float(torch.finfo(torch.float32).tiny) * 0.5,  # subnormal
        }
        for i, v in specials.items():
            base[i] = v
            target[i] = v if i % 2 == 0 else -v  # change some special values too
        target[4] = float("nan")  # NaN payload bits must round-trip
        target[9] = 0.0
        fs.save("c1", {"w": base})
        s2 = fs.save("c2", {"w": target})
        assert s2.delta_count == 1
        loaded = fs.load("c2")["w"]
        assert bytes(loaded.reshape(-1).view(torch.uint8).numpy()) == bytes(
            target.reshape(-1).view(torch.uint8).numpy()
        )
        assert bits_equal(fs.load("c1")["w"], base)
        fs.close()

    def test_corrupted_delta_payload_detected(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=5)
        t = make_base(shape=(64, 64))
        fs.save("c1", {"w": t})
        fs.save("c2", {"w": perturb(t, seed=2)})
        m2 = fs.manifests.load("c2")
        a = m2["anchors"][m2["tensors"]["w"]]
        pack_path = fs.pack_manager.packs_dir / a["pack_id"]
        with open(pack_path, "r+b") as f:
            f.seek(a["offset"])
            b = f.read(1)
            f.seek(a["offset"])
            f.write(bytes([b[0] ^ 0xFF]))
        fs.close()

        fs2 = TensorAnchorFS(tmp_path / "store")
        with pytest.raises(IntegrityError):
            fs2.load("c2")
        # old checkpoint untouched
        assert bits_equal(fs2.load("c1")["w"], t)
        fs2.close()


class TestMultiVersionRestore:
    def test_mixed_history_all_versions_restore(self, tmp_path):
        fs = make_fs(tmp_path, max_delta_chain=3)
        g = torch.Generator().manual_seed(123)
        w = torch.randn(128, 128, generator=g)
        b = torch.randn(128, generator=g)
        frozen = torch.randn(64, generator=g)
        history = {}
        for i in range(1, 8):
            if i > 1:
                mode = i % 3
                if mode == 0:
                    w = torch.randn(128, 128, generator=g)  # big change -> FULL
                else:
                    w = (w + 1e-4 * torch.randn(128, 128, generator=g)).float()
                b = (b + 1e-4 * torch.randn(128, generator=g)).float()
            history[f"c{i}"] = {"w": w.clone(), "b": b.clone(), "frozen": frozen.clone()}
            fs.save(f"c{i}", {"w": w, "b": b, "frozen": frozen})
        for cid, expected in history.items():
            loaded = fs.load(cid)
            for name, t in expected.items():
                assert bits_equal(loaded[name], t), (cid, name)
        info = fs.storage_info()
        assert info["unique_anchors"] < sum(3 for _ in history) + 1
        assert info["logical_bytes"] > info["stored_bytes"]
        assert info["delta_records"] > 0
        fs.close()
