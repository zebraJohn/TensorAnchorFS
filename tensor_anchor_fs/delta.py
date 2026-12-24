"""XOR bit-delta: exact, lossless incremental representation.

D_t = bits(X_t) XOR bits(X_{t-1})
X_t = bits(X_{t-1}) XOR D_t

Pure bit operations over raw bytes, so restoration is strictly bit-exact
for every dtype / special value (NaN payloads, -0.0, subnormals, ...).
"""

from __future__ import annotations

import numpy as np


def xor_bytes(a: bytes | bytearray | memoryview, b: bytes | bytearray | memoryview) -> bytes:
    """Bitwise XOR of two equal-length byte buffers."""
    a_arr = np.frombuffer(a, dtype=np.uint8)
    b_arr = np.frombuffer(b, dtype=np.uint8)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"xor_bytes length mismatch: {a_arr.size} != {b_arr.size}")
    return np.bitwise_xor(a_arr, b_arr).tobytes()


def apply_xor_delta(base: bytes | bytearray | memoryview, delta: bytes | bytearray | memoryview) -> bytes:
    """Restore target bytes from base bytes and XOR delta (XOR is its own inverse)."""
    return xor_bytes(base, delta)
