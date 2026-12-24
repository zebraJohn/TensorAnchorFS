"""Tensor byte views (zero-copy), hashing, dtype conversion and structure encoding."""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def _cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    if not t.is_contiguous():
        t = t.contiguous()
    return t


def raw_tensor_bytes_view(tensor: torch.Tensor) -> memoryview:
    """Zero-copy, uncompressed raw byte view of a tensor.

    For CPU tensors the returned memoryview aliases the tensor's storage.
    Non-CPU or non-contiguous tensors are converted first (that step copies).
    """
    t = _cpu_contiguous(tensor)
    if t.numel() == 0:
        return memoryview(b"")
    byte_t = t.reshape(-1).view(torch.uint8)
    return memoryview(byte_t.numpy())


def tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(raw_tensor_bytes_view(tensor))


def hash_bytes(buf: bytes | bytearray | memoryview, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    h.update(buf)
    return h.hexdigest()


def tensor_content_hash(tensor: torch.Tensor, algorithm: str = "sha256") -> str:
    """Content hash over the *uncompressed* raw bytes of the tensor."""
    return hash_bytes(raw_tensor_bytes_view(tensor), algorithm)


def dtype_name(dtype: str | torch.dtype) -> str:
    if isinstance(dtype, str):
        return dtype
    return str(dtype).replace("torch.", "")


def dtype_from_name(name: str) -> torch.dtype:
    dt = getattr(torch, name, None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"unknown torch dtype: {name}")
    return dt


def dtype_element_size(dtype: str | torch.dtype) -> int:
    dt = dtype_from_name(dtype) if isinstance(dtype, str) else dtype
    return int(torch.empty(0, dtype=dt).element_size())


def tensor_from_bytes(data: bytes | bytearray | memoryview, dtype: str | torch.dtype, shape) -> torch.Tensor:
    dt = dtype_from_name(dtype) if isinstance(dtype, str) else dtype
    raw = bytes(data)
    if len(raw) == 0:
        return torch.empty(tuple(shape), dtype=dt)
    buf = bytearray(raw)
    base = torch.frombuffer(buf, dtype=torch.uint8)
    return base.view(dt).reshape(tuple(shape))


# ---------------------------------------------------------------------------
# Structure encoding for nested state dicts (model + optimizer + ...)
# ---------------------------------------------------------------------------
# Node encodings (JSON-compatible):
#   {"t": <flat tensor key>}           tensor leaf
#   {"v": <scalar>}                    scalar leaf (None/bool/int/float/str)
#   {"l": [...]}                       list
#   {"u": [...]}                       tuple
#   {"d": [[<key>, node], ...]}        dict (key types preserved)


def _encode_key(k: Any) -> dict:
    if k is None:
        return {"n": None}
    if isinstance(k, bool):
        return {"b": k}
    if isinstance(k, int):
        return {"i": k}
    if isinstance(k, float):
        return {"f": k}
    if isinstance(k, str):
        return {"s": k}
    raise TypeError(f"unsupported dict key type: {type(k).__name__}")


def _decode_key(node: dict) -> Any:
    if "n" in node:
        return None
    if "b" in node:
        return bool(node["b"])
    if "i" in node:
        return int(node["i"])
    if "f" in node:
        return float(node["f"])
    if "s" in node:
        return str(node["s"])
    raise ValueError(f"malformed encoded dict key: {node!r}")


def encode_structure(obj: Any) -> tuple[dict, dict[str, torch.Tensor]]:
    """Split a nested structure into (JSON-able meta, flat tensor dict).

    Tensor keys are derived from their path (e.g. "model.weight", "state.0.exp_avg").
    """
    flat: dict[str, torch.Tensor] = {}
    used: set[str] = set()

    def key_for(path: list[str]) -> str:
        key = ".".join(path) if path else "tensor"
        candidate = key
        n = 1
        while candidate in used:
            candidate = f"{key}#{n}"
            n += 1
        used.add(candidate)
        return candidate

    def enc(x: Any, path: list[str]) -> dict:
        if isinstance(x, torch.Tensor):
            key = key_for(path)
            flat[key] = x
            return {"t": key}
        if isinstance(x, dict):
            return {
                "d": [
                    [_encode_key(k), enc(v, path + [str(k)])]
                    for k, v in x.items()
                ]
            }
        if isinstance(x, list):
            return {"l": [enc(v, path + [str(i)]) for i, v in enumerate(x)]}
        if isinstance(x, tuple):
            return {"u": [enc(v, path + [str(i)]) for i, v in enumerate(x)]}
        if x is None or isinstance(x, (bool, int, float, str)):
            return {"v": x}
        raise TypeError(f"unsupported leaf type {type(x).__name__} at path {'.'.join(path)!r}")

    meta = enc(obj, [])
    return meta, flat


def decode_structure(meta: dict, tensors: dict[str, torch.Tensor]) -> Any:
    def dec(node: dict) -> Any:
        if "t" in node:
            return tensors[node["t"]]
        if "v" in node:
            return node["v"]
        if "l" in node:
            return [dec(v) for v in node["l"]]
        if "u" in node:
            return tuple(dec(v) for v in node["u"])
        if "d" in node:
            return {_decode_key(k): dec(v) for k, v in node["d"]}
        raise ValueError(f"malformed structure node: {node!r}")

    return dec(meta)
