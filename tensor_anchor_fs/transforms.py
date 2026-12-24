"""Byte-plane transforms applied to raw payloads before compression.

byte-shuffle transposes the payload viewed as an (n_elements, itemsize) byte
matrix, grouping bytes of equal significance into contiguous planes. Float
tensors / XOR deltas have correlated byte planes (sign+exponent, high mantissa,
low mantissa), so zstd compresses the transposed layout better. The transform
is length-preserving and exactly invertible.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_TRANSFORMS = ("none", "byteshuffle")


def byte_shuffle(data: bytes | bytearray | memoryview, itemsize: int) -> bytes:
    raw = bytes(data)
    if itemsize <= 1 or len(raw) == 0 or len(raw) % itemsize != 0:
        return raw
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, itemsize)
    return arr.T.tobytes()


def byte_unshuffle(data: bytes | bytearray | memoryview, itemsize: int) -> bytes:
    raw = bytes(data)
    if itemsize <= 1 or len(raw) == 0 or len(raw) % itemsize != 0:
        return raw
    n = len(raw) // itemsize
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(itemsize, n)
    return arr.T.tobytes()


def apply_transform(
    data: bytes | bytearray | memoryview, itemsize: int, transform: str = "none"
) -> bytes:
    if transform == "none":
        return bytes(data)
    if transform == "byteshuffle":
        return byte_shuffle(data, itemsize)
    raise ValueError(f"unsupported transform: {transform!r}")


def apply_inverse_transform(
    data: bytes | bytearray | memoryview, itemsize: int, transform: str = "none"
) -> bytes:
    if transform == "none":
        return bytes(data)
    if transform == "byteshuffle":
        return byte_unshuffle(data, itemsize)
    raise ValueError(f"unsupported transform: {transform!r}")
