import threading
import time

import pytest
import torch

import tensor_anchor_fs.engine as engine_mod
from tensor_anchor_fs import Config, TensorAnchorFS


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def rand(seed=0, shape=(128, 128)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def make_fs(root, **cfg_kw):
    defaults = dict(
        enable_delta=True,
        delta_alpha=0.7,
        max_delta_chain=5,
        pack_max_size=64 * 1024 * 1024,
        buffer_flush_size=32 * 1024 * 1024,
        max_workers=4,
    )
    defaults.update(cfg_kw)
    return TensorAnchorFS(root, config=Config(**defaults))


def make_state(seed=0):
    return {
        "w1": rand(seed, (128, 128)),
        "b1": rand(seed + 1, (128,)),
        "w2": rand(seed + 2, (128, 128)).to(torch.bfloat16),
        "w3": rand(seed + 3, (256, 64)),
        "i1": torch.randint(
            0, 100, (1000,), dtype=torch.int64,
            generator=torch.Generator().manual_seed(seed + 7),
        ),
        "s1": torch.tensor([True, False, True]),
        "w4": rand(seed + 4, (64, 64)).to(torch.float16),
        "w5": rand(seed + 5, (32, 32)),
    }


def perturb(t, eps=1e-4, seed=9):
    g = torch.Generator().manual_seed(seed)
    return (t + eps * torch.randn(t.shape, generator=g)).to(t.dtype)


class TestParallelEquivalence:
    def test_parallel_matches_serial_results(self, tmp_path):
        states = [
            make_state(0),
            {k: perturb(v, 1e-4, i + 1) if v.is_floating_point() and v.dtype != torch.bool else v
             for i, (k, v) in enumerate(make_state(0).items())},
        ]
        fs1 = make_fs(tmp_path / "serial", max_workers=1)
        fs4 = make_fs(tmp_path / "parallel", max_workers=4)
        for i, state in enumerate(states):
            s1 = fs1.save(f"c{i}", state, step=i)
            s4 = fs4.save(f"c{i}", state, step=i)
            assert s1.tensor_count == s4.tensor_count
            assert s1.written_records == s4.written_records
            assert s1.written_bytes == s4.written_bytes
            assert s1.full_count == s4.full_count
            assert s1.delta_count == s4.delta_count
            assert s1.ref_count == s4.ref_count

        for i in range(len(states)):
            m1 = fs1.manifests.load(f"c{i}")
            m4 = fs4.manifests.load(f"c{i}")
            assert m1["tensors"] == m4["tensors"]
            assert m1["anchors"] == m4["anchors"]
            loaded1 = fs1.load(f"c{i}")
            loaded4 = fs4.load(f"c{i}")
            for k in states[i]:
                assert bits_equal(loaded1[k], states[i][k]), k
                assert bits_equal(loaded4[k], states[i][k]), k
        fs1.close()
        fs4.close()

    def test_parallel_delta_chain_bit_exact(self, tmp_path):
        fs = make_fs(tmp_path / "store", max_workers=4)
        t = rand(0, (256, 256))
        history = [t]
        fs.save("c0", {"w": t})
        for i in range(1, 4):
            t = perturb(t, 1e-4, seed=i)
            history.append(t)
            fs.save(f"c{i}", {"w": t})
        for i, expected in enumerate(history):
            assert bits_equal(fs.load(f"c{i}")["w"], expected), i
        fs.close()

    def test_zero_or_negative_max_workers_treated_as_serial(self, tmp_path):
        for bad in (0, -1):
            fs = make_fs(tmp_path / f"store{bad}", max_workers=bad)
            state = {"a": rand(0), "b": rand(1)}
            fs.save("c0", state)
            loaded = fs.load("c0")
            assert bits_equal(loaded["a"], state["a"])
            fs.close()

    def test_hashing_and_compression_use_multiple_threads(self, tmp_path, monkeypatch):
        hash_threads = set()
        compress_threads = set()
        real_hash = engine_mod.hash_bytes
        real_compress = engine_mod.compress

        def slow_hash(buf, algorithm="sha256"):
            time.sleep(0.02)  # keep worker busy so the pool grows
            hash_threads.add(threading.get_ident())
            return real_hash(buf, algorithm)

        def slow_compress(data, codec="zstd", level=3):
            time.sleep(0.01)
            compress_threads.add(threading.get_ident())
            return real_compress(data, codec, level)

        monkeypatch.setattr(engine_mod, "hash_bytes", slow_hash)
        monkeypatch.setattr(engine_mod, "compress", slow_compress)

        fs = make_fs(tmp_path / "store", max_workers=4)
        fs.save("c0", make_state(0))
        fs.save("c1", {k: perturb(v) if v.is_floating_point() and v.dtype != torch.bool else v
                       for k, v in make_state(0).items()})
        fs.close()

        assert len(hash_threads) >= 2, f"hashing not parallel: {hash_threads}"
        assert len(compress_threads) >= 2, f"compression not parallel: {compress_threads}"

    def test_worker_error_propagates_and_aborts_cleanly(self, tmp_path, monkeypatch):
        calls = {"n": 0}
        real_compress = engine_mod.compress

        def flaky_compress(data, codec="zstd", level=3):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("simulated compression failure in worker")
            return real_compress(data, codec, level)

        monkeypatch.setattr(engine_mod, "compress", flaky_compress)
        fs = make_fs(tmp_path / "store", max_workers=4)
        with pytest.raises(RuntimeError, match="simulated compression failure"):
            fs.save("c0", make_state(0))
        assert fs.manifests.list_ids() == []
        assert fs.journal.pending_transactions() == []
        fs.close()

        fs2 = make_fs(tmp_path / "store", max_workers=4)
        assert fs2.manifests.list_ids() == []
        fs2.save("c1", make_state(0))
        loaded = fs2.load("c1")
        for k, v in make_state(0).items():
            assert bits_equal(loaded[k], v)
        fs2.close()
