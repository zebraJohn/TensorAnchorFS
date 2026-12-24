"""Physical payload compression codecs ("none" | "zstd")."""

from __future__ import annotations

import zstandard


def compress(data: bytes | bytearray | memoryview, codec: str = "zstd", level: int = 3) -> bytes:
    if codec == "none":
        return bytes(data)
    if codec == "zstd":
        return zstandard.ZstdCompressor(level=level).compress(data)
    raise ValueError(f"unsupported codec: {codec}")


def decompress(data: bytes, codec: str = "zstd", raw_size: int | None = None) -> bytes:
    if codec == "none":
        return bytes(data)
    if codec == "zstd":
        dctx = zstandard.ZstdDecompressor()
        if raw_size is not None:
            return dctx.decompress(data, max_output_size=raw_size)
        return dctx.decompress(data)
    raise ValueError(f"unsupported codec: {codec}")
