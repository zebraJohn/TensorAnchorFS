"""Configuration for TensorAnchorFS (persisted as config.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class Config:
    # Packfile / aggregation (initial values, calibrated by phase 0 measurement)
    pack_max_size: int = 256 * 1024 * 1024
    buffer_flush_size: int = 8 * 1024 * 1024
    small_threshold: int = 64 * 1024
    medium_threshold: int = 4 * 1024 * 1024

    # Delta storage (XOR bit-delta)
    delta_alpha: float = 0.7
    max_delta_chain: int = 5
    enable_delta: bool = True
    delta_transform: str = "byteshuffle"  # "none" | "byteshuffle" (applied before zstd)
    full_transform: str = "none"          # "none" | "byteshuffle" (applied before zstd)

    # Dedup / aggregation / compression switches (also used for ablation)
    enable_dedup: bool = True
    enable_aggregation: bool = True
    codec: str = "zstd"
    compression_level: int = 3

    # Integrity / concurrency
    verify_on_load: bool = True
    max_workers: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
