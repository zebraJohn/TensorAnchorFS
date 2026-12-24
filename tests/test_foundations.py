import dataclasses
import hashlib
import json

import numpy as np
import pytest
import torch

from tensor_anchor_fs.codec import compress, decompress
from tensor_anchor_fs.config import Config
from tensor_anchor_fs.delta import apply_xor_delta, xor_bytes
from tensor_anchor_fs.tensors import (
    decode_structure,
    encode_structure,
    hash_bytes,
    raw_tensor_bytes_view,
    tensor_content_hash,
    tensor_from_bytes,
)


class TestConfig:
    def test_defaults_match_plan(self):
        c = Config()
        assert c.small_threshold == 64 * 1024
        assert c.medium_threshold == 4 * 1024 * 1024
        assert c.delta_alpha == 0.7
        assert c.max_delta_chain == 5
        assert c.codec == "zstd"
        assert c.enable_dedup is True
        assert c.enable_delta is True
        assert c.enable_aggregation is True

    def test_json_roundtrip(self, tmp_path):
        c = Config(pack_max_size=1234, delta_alpha=0.5, codec="none")
        p = tmp_path / "config.json"
        c.save(p)
        assert json.loads(p.read_text(encoding="utf-8"))["pack_max_size"] == 1234
        assert Config.load(p) == c


class TestCodec:
    @pytest.mark.parametrize("codec", ["none", "zstd"])
    def test_roundtrip(self, codec):
        data = b"hello world " * 1000
        enc = compress(data, codec, level=3)
        assert decompress(enc, codec) == data

    def test_none_is_identity(self):
        data = b"\x00\x01\x02"
        assert compress(data, "none", 3) == data
        assert decompress(data, "none") == data

    def test_zstd_actually_compresses(self):
        data = b"A" * 100_000
        assert len(compress(data, "zstd", 3)) < len(data) // 10


class TestTensors:
    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.uint8, torch.bool],
    )
    def test_raw_view_hash_matches_torch_bytes(self, dtype):
        t = (torch.randn(17, 13) * 10).to(dtype) if dtype != torch.bool else torch.rand(17, 13) > 0.5
        view = raw_tensor_bytes_view(t)
        expected = t.contiguous().view(torch.uint8).numpy().tobytes()
        assert bytes(view) == expected
        assert hash_bytes(view) == hashlib.sha256(expected).hexdigest()
        assert tensor_content_hash(t) == hashlib.sha256(expected).hexdigest()

    def test_raw_view_is_zero_copy_cpu(self):
        t = torch.arange(100, dtype=torch.float32)
        view = raw_tensor_bytes_view(t)
        t[0] = 12345.0
        assert float(np.frombuffer(view, dtype=np.float32)[0]) == 12345.0

    def test_raw_view_handles_non_contiguous(self):
        t = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
        assert not t.is_contiguous()
        view = raw_tensor_bytes_view(t)
        expected = t.contiguous().view(torch.uint8).numpy().tobytes()
        assert bytes(view) == expected

    def test_raw_view_handles_scalar(self):
        t = torch.tensor(3.5, dtype=torch.float32)
        assert bytes(raw_tensor_bytes_view(t)) == t.reshape(-1).view(torch.uint8).numpy().tobytes()

    def test_raw_view_handles_empty_tensor(self):
        t = torch.empty(0, 4, dtype=torch.float32)
        assert bytes(raw_tensor_bytes_view(t)) == b""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda not available")
    def test_raw_view_gpu(self):
        t = torch.randn(8, 8, device="cuda", dtype=torch.float32)
        assert bytes(raw_tensor_bytes_view(t)) == t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()

    @pytest.mark.parametrize(
        "dtype",
        [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.bool],
    )
    @pytest.mark.parametrize("shape", [(3, 5), (), (0, 2)])
    def test_tensor_from_bytes_bit_exact(self, dtype, shape):
        if dtype == torch.bool:
            t = torch.rand(shape) > 0.5 if shape != () else torch.tensor(True)
        elif dtype in (torch.int64,):
            t = torch.randint(-100, 100, shape, dtype=dtype)
        else:
            t = torch.randn(shape).to(dtype) if shape != () else torch.tensor(1.5).to(dtype)
        raw = bytes(raw_tensor_bytes_view(t))
        restored = tensor_from_bytes(raw, str(t.dtype).replace("torch.", ""), list(t.shape))
        assert restored.dtype == t.dtype
        assert tuple(restored.shape) == tuple(t.shape)
        assert torch.equal(
            restored.reshape(-1).view(torch.uint8), t.reshape(-1).view(torch.uint8)
        )

    def test_encode_decode_nested_structure(self):
        tensors_in = {
            "model.weight": torch.randn(4, 4),
            "model.bias": torch.randn(4),
            "opt.m": torch.randn(4, 4),
        }
        obj = {
            "state": {0: {"step": 3, "exp_avg": tensors_in["opt.m"], "flag": True}},
            "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999), "params": [0], "extra": None}],
            "model": {"weight": tensors_in["model.weight"], "bias": tensors_in["model.bias"]},
        }
        meta, flat = encode_structure(obj)
        assert set(flat) == {"state.0.exp_avg", "model.weight", "model.bias"}
        json.dumps(meta)  # meta must be JSON serializable
        restored_tensors = {k: v.clone() for k, v in flat.items()}
        restored = decode_structure(meta, restored_tensors)
        assert restored["state"][0]["step"] == 3
        assert restored["state"][0]["flag"] is True
        assert isinstance(restored["param_groups"], list)
        assert restored["param_groups"][0]["betas"] == (0.9, 0.999)
        assert restored["param_groups"][0]["extra"] is None
        assert torch.equal(restored["state"][0]["exp_avg"], tensors_in["opt.m"])
        assert torch.equal(restored["model"]["weight"], tensors_in["model.weight"])
        # tensor leaves in decoded structure are the same objects as the flat dict
        assert restored["model"]["bias"].data_ptr() == restored_tensors["model.bias"].data_ptr()

    def test_encode_rejects_unsupported_leaf(self):
        with pytest.raises(TypeError):
            encode_structure({"bad": object()})


class TestDelta:
    def test_xor_roundtrip_bytes(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, 1000, dtype=np.uint8).tobytes()
        b = rng.integers(0, 256, 1000, dtype=np.uint8).tobytes()
        d = xor_bytes(a, b)
        assert apply_xor_delta(a, d) == b
        assert apply_xor_delta(b, xor_bytes(a, b)) == a

    def test_xor_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            xor_bytes(b"abc", b"ab")

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_xor_delta_bit_exact_restore(self, dtype):
        rng = torch.Generator().manual_seed(42)
        base = torch.randn(4096, generator=rng).to(dtype)
        target = (base.float() + 1e-3 * torch.randn(4096, generator=rng)).to(dtype)
        base_bytes = bytes(raw_tensor_bytes_view(base))
        target_bytes = bytes(raw_tensor_bytes_view(target))
        delta = xor_bytes(base_bytes, target_bytes)
        restored_bytes = apply_xor_delta(base_bytes, delta)
        restored = tensor_from_bytes(restored_bytes, str(dtype).replace("torch.", ""), list(target.shape))
        assert restored_bytes == target_bytes
        assert torch.equal(restored.view(torch.uint8), target.view(torch.uint8))

    def test_xor_delta_bit_exact_special_values(self):
        specials = torch.tensor(
            [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-40, -1e-40, 3.4028235e38, 1.0, -1.0],
            dtype=torch.float32,
        )
        base = torch.randn(10, generator=torch.Generator().manual_seed(7))
        a = bytes(raw_tensor_bytes_view(base))
        b = bytes(raw_tensor_bytes_view(specials))
        restored = apply_xor_delta(a, xor_bytes(a, b))
        assert restored == b  # byte equality incl. NaN payload bits
