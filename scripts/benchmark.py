"""Phase 5 style benchmark: baselines + ablations for TensorAnchorFS.

Schemes (per plan.md section 9.1 / 9.3):
  baseline_torch_save       torch.save (uncompressed)
  baseline_torch_save_zstd  torch.save + zstd            (Baseline-4: compression control)
  baseline_per_tensor       plain per-tensor files, no aggregation (Baseline-3)
  baseline_dcp              PyTorch Distributed Checkpoint (single-process gloo)
  ours_A                    dedup on,  delta off, aggregation off, zstd
  ours_B                    dedup on,  delta on,  aggregation off, zstd
  ours_C                    dedup on,  delta on,  aggregation on,  zstd  (= Ours)
  ours_Cprime               ours_C with compression off (isolates compression)
  ours_D                    dedup off, delta off, aggregation on,  zstd

Usage:
  python scripts/benchmark.py --out results/benchmark.json
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import zstandard  # noqa: E402

from scripts.tiny_model import TinyLM, train_step  # noqa: E402
from tensor_anchor_fs import Config, TensorAnchorFS  # noqa: E402
from tensor_anchor_fs.tensors import (  # noqa: E402
    decode_structure,
    encode_structure,
    raw_tensor_bytes_view,
    tensor_from_bytes,
)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def dir_stats(path: str | Path) -> dict:
    files = [p for p in Path(path).rglob("*") if p.is_file()]
    return {
        "total_bytes": sum(p.stat().st_size for p in files),
        "file_count": len(files),
    }


def logical_bytes_of(states: list[dict]) -> int:
    total = 0
    for state in states:
        _, flat = encode_structure(state)
        for t in flat.values():
            total += t.numel() * t.element_size()
    return total


def collect_states(args) -> tuple[list[dict], int]:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1234)
    model = TinyLM(vocab=args.vocab, d_model=args.d_model, n_layers=args.n_layers, max_seq=args.seq)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    states: list[dict] = []

    def snap():
        states.append(
            {
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "optimizer": copy.deepcopy(opt.state_dict()),
            }
        )

    snap()
    for step in range(1, args.steps + 1):
        train_step(model, opt, vocab=args.vocab, batch=args.batch, seq=args.seq, generator=gen)
        if step % args.gap == 0:
            snap()
            if len(states) >= args.checkpoints:
                break
    return states, logical_bytes_of(states)


def verify_last_model(loaded: dict, expected: dict) -> bool:
    lm = loaded["model"] if "model" in loaded else loaded
    em = expected["model"]
    if set(lm.keys()) != set(em.keys()):
        return False
    return all(bits_equal(lm[k], em[k]) for k in em)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def eval_torch_save(states, root, logical):
    root.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.perf_counter(), time.process_time()
    for i, state in enumerate(states):
        torch.save(state, root / f"ckpt_{i:03d}.pt")
    write_t = time.perf_counter() - t0
    cpu = time.process_time() - c0
    st = dir_stats(root)

    t0, c0 = time.perf_counter(), time.process_time()
    last = None
    for i in range(len(states)):
        last = torch.load(root / f"ckpt_{i:03d}.pt", weights_only=False)
    load_t = time.perf_counter() - t0
    cpu += time.process_time() - c0
    return {
        **st,
        "write_time_s": round(write_t, 4),
        "load_time_s": round(load_t, 4),
        "write_throughput_mb_s": round(logical / 1e6 / max(write_t, 1e-9), 1),
        "load_throughput_mb_s": round(logical / 1e6 / max(load_t, 1e-9), 1),
        "cpu_time_s": round(cpu, 4),
        "verified": verify_last_model(last, states[-1]),
    }


def eval_torch_save_zstd(states, root, logical, level=3):
    root.mkdir(parents=True, exist_ok=True)
    zc = zstandard.ZstdCompressor(level=level)
    t0, c0 = time.perf_counter(), time.process_time()
    for i, state in enumerate(states):
        buf = io.BytesIO()
        torch.save(state, buf)
        (root / f"ckpt_{i:03d}.pt.zst").write_bytes(zc.compress(buf.getvalue()))
    write_t = time.perf_counter() - t0
    cpu = time.process_time() - c0
    st = dir_stats(root)

    zd = zstandard.ZstdDecompressor()
    t0, c0 = time.perf_counter(), time.process_time()
    last = None
    for i in range(len(states)):
        raw = zd.decompress((root / f"ckpt_{i:03d}.pt.zst").read_bytes())
        last = torch.load(io.BytesIO(raw), weights_only=False)
    load_t = time.perf_counter() - t0
    cpu += time.process_time() - c0
    return {
        **st,
        "write_time_s": round(write_t, 4),
        "load_time_s": round(load_t, 4),
        "write_throughput_mb_s": round(logical / 1e6 / max(write_t, 1e-9), 1),
        "load_throughput_mb_s": round(logical / 1e6 / max(load_t, 1e-9), 1),
        "cpu_time_s": round(cpu, 4),
        "verified": verify_last_model(last, states[-1]),
    }


def eval_per_tensor(states, root, logical):
    root.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.perf_counter(), time.process_time()
    for i, state in enumerate(states):
        cdir = root / f"ckpt_{i:03d}"
        cdir.mkdir()
        structure, flat = encode_structure(state)
        entries = []
        for j, (key, t) in enumerate(flat.items()):
            fname = f"t_{j:04d}.bin"
            raw = bytes(raw_tensor_bytes_view(t))
            (cdir / fname).write_bytes(raw)
            entries.append(
                {"key": key, "file": fname, "dtype": str(t.dtype).replace("torch.", ""),
                 "shape": list(t.shape), "size": len(raw)}
            )
        (cdir / "meta.json").write_text(
            json.dumps({"structure": structure, "tensors": entries}), encoding="utf-8"
        )
    write_t = time.perf_counter() - t0
    cpu = time.process_time() - c0
    st = dir_stats(root)

    t0, c0 = time.perf_counter(), time.process_time()
    last = None
    for i in range(len(states)):
        cdir = root / f"ckpt_{i:03d}"
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        flat = {}
        for e in meta["tensors"]:
            raw = (cdir / e["file"]).read_bytes()
            flat[e["key"]] = tensor_from_bytes(raw, e["dtype"], e["shape"])
        last = decode_structure(meta["structure"], flat)
    load_t = time.perf_counter() - t0
    cpu += time.process_time() - c0
    return {
        **st,
        "write_time_s": round(write_t, 4),
        "load_time_s": round(load_t, 4),
        "write_throughput_mb_s": round(logical / 1e6 / max(write_t, 1e-9), 1),
        "load_throughput_mb_s": round(logical / 1e6 / max(load_t, 1e-9), 1),
        "cpu_time_s": round(cpu, 4),
        "verified": verify_last_model(last, states[-1]),
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def eval_dcp(states, root, logical, model_kwargs):
    import torch.distributed as dist
    from torch.distributed.checkpoint import FileSystemWriter, load as dcp_load, save as dcp_save
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(_free_port()))
    created = False
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=0, world_size=1)
        created = True
    try:
        model = TinyLM(**model_kwargs)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        t0, c0 = time.perf_counter(), time.process_time()
        for i, state in enumerate(states):
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            msd, osd = get_state_dict(model, opt)
            cdir = root / f"ckpt_{i:03d}"
            dcp_save(
                {"model": msd, "optimizer": osd},
                storage_writer=FileSystemWriter(str(cdir)),
                checkpoint_id=str(cdir),
            )
        write_t = time.perf_counter() - t0
        cpu = time.process_time() - c0
        st = dir_stats(root)

        t0, c0 = time.perf_counter(), time.process_time()
        last = None
        for i in range(len(states)):
            m2 = TinyLM(**model_kwargs)
            o2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
            msd2, osd2 = get_state_dict(m2, o2)
            dcp_load(
                {"model": msd2, "optimizer": osd2},
                storage_reader=None,
                checkpoint_id=str(root / f"ckpt_{i:03d}"),
            )
            set_state_dict(m2, o2, model_state_dict=msd2, optim_state_dict=osd2)
            last = {"model": {k: v.detach().clone() for k, v in m2.state_dict().items()}}
        load_t = time.perf_counter() - t0
        cpu += time.process_time() - c0
    finally:
        if created:
            dist.destroy_process_group()
    return {
        **st,
        "write_time_s": round(write_t, 4),
        "load_time_s": round(load_t, 4),
        "write_throughput_mb_s": round(logical / 1e6 / max(write_t, 1e-9), 1),
        "load_throughput_mb_s": round(logical / 1e6 / max(load_t, 1e-9), 1),
        "cpu_time_s": round(cpu, 4),
        "verified": verify_last_model(last, states[-1]),
    }


# ---------------------------------------------------------------------------
# Ours (with ablation switches)
# ---------------------------------------------------------------------------
def eval_ours(states, root, logical, cfg_kwargs, gap):
    cfg = Config(**cfg_kwargs)
    fs = TensorAnchorFS(root, config=cfg)
    t0, c0 = time.perf_counter(), time.process_time()
    for i, state in enumerate(states):
        fs.save(f"ckpt_{i:03d}", state, step=i * gap)
    write_t = time.perf_counter() - t0
    cpu = time.process_time() - c0
    fs.close()
    st = dir_stats(root)

    t0, c0 = time.perf_counter(), time.process_time()
    fs2 = TensorAnchorFS(root)
    last = None
    for i in range(len(states)):
        last = fs2.load(f"ckpt_{i:03d}")
    load_t = time.perf_counter() - t0
    cpu += time.process_time() - c0
    info = fs2.storage_info()
    fs2.close()
    return {
        **st,
        "write_time_s": round(write_t, 4),
        "load_time_s": round(load_t, 4),
        "write_throughput_mb_s": round(logical / 1e6 / max(write_t, 1e-9), 1),
        "load_throughput_mb_s": round(logical / 1e6 / max(load_t, 1e-9), 1),
        "cpu_time_s": round(cpu, 4),
        "verified": verify_last_model(last, states[-1]),
        "unique_anchors": info["unique_anchors"],
        "full_records": info["full_records"],
        "delta_records": info["delta_records"],
        "dedup_refs": info["dedup_refs"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--gap", type=int, default=10)
    ap.add_argument("--checkpoints", type=int, default=5)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--delta-alpha", type=float, default=0.7)
    ap.add_argument("--max-chain", type=int, default=5)
    ap.add_argument("--delta-transform", default="byteshuffle", choices=["none", "byteshuffle"])
    ap.add_argument("--full-transform", default="none", choices=["none", "byteshuffle"])
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--alpha-sweep", default="", help="comma list, e.g. 0.7,0.8,0.85,0.9 (ours_C only)")
    ap.add_argument("--skip-dcp", action="store_true")
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    states, logical = collect_states(args)
    model_kwargs = dict(
        vocab=args.vocab, d_model=args.d_model, n_layers=args.n_layers, max_seq=args.seq
    )
    base_cfg = dict(
        delta_alpha=args.delta_alpha,
        max_delta_chain=args.max_chain,
        delta_transform=args.delta_transform,
        full_transform=args.full_transform,
        max_workers=args.max_workers,
        pack_max_size=64 * 1024 * 1024,
        buffer_flush_size=8 * 1024 * 1024,
    )
    schemes: dict[str, dict] = {}
    work = Path(tempfile.mkdtemp(prefix="tafs_bench_"))
    try:
        schemes["baseline_torch_save"] = eval_torch_save(states, work / "torch_save", logical)
        schemes["baseline_torch_save_zstd"] = eval_torch_save_zstd(
            states, work / "torch_save_zstd", logical
        )
        schemes["baseline_per_tensor"] = eval_per_tensor(states, work / "per_tensor", logical)
        if not args.skip_dcp:
            try:
                schemes["baseline_dcp"] = eval_dcp(states, work / "dcp", logical, model_kwargs)
            except Exception as exc:  # keep other results even if DCP fails
                schemes["baseline_dcp"] = {"error": f"{type(exc).__name__}: {exc}"}

        ours_variants = {
            "ours_A": dict(enable_dedup=True, enable_delta=False, enable_aggregation=False, codec="zstd"),
            "ours_B": dict(enable_dedup=True, enable_delta=True, enable_aggregation=False, codec="zstd"),
            "ours_C": dict(enable_dedup=True, enable_delta=True, enable_aggregation=True, codec="zstd"),
            "ours_Cprime": dict(enable_dedup=True, enable_delta=True, enable_aggregation=True, codec="none"),
            "ours_D": dict(enable_dedup=False, enable_delta=False, enable_aggregation=True, codec="zstd"),
        }
        for name, over in ours_variants.items():
            cfg = dict(base_cfg)
            cfg.update(over)
            schemes[name] = eval_ours(states, work / name, logical, cfg, args.gap)

        if args.alpha_sweep.strip():
            alphas = sorted({float(x) for x in args.alpha_sweep.split(",") if x.strip()})
            for alpha in alphas:
                name = f"ours_C_alpha_{alpha:g}"
                cfg = dict(base_cfg)
                cfg.update(
                    enable_dedup=True,
                    enable_delta=True,
                    enable_aggregation=True,
                    codec="zstd",
                    delta_alpha=alpha,
                )
                schemes[name] = eval_ours(states, work / name, logical, cfg, args.gap)
    finally:
        import shutil

        shutil.rmtree(work, ignore_errors=True)

    result = {
        "model": model_kwargs,
        "training": {
            "steps": args.steps,
            "gap": args.gap,
            "tensors": len(states),
            "checkpoints": len(states),
            "logical_bytes_per_checkpoint": logical // max(1, len(states)),
            "logical_bytes_total": logical,
        },
        "config": base_cfg,
        "schemes": schemes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    header = f"{'scheme':24} {'bytes':>11} {'files':>6} {'write_s':>8} {'load_s':>8} {'wr_MB/s':>8} {'ld_MB/s':>8} {'cpu_s':>7} ok"
    print(header)
    print("-" * len(header))
    for name, m in schemes.items():
        if "error" in m:
            print(f"{name:24} ERROR: {m['error']}")
            continue
        print(
            f"{name:24} {m['total_bytes']:11d} {m['file_count']:6d} {m['write_time_s']:8.3f} "
            f"{m['load_time_s']:8.3f} {m['write_throughput_mb_s']:8.1f} "
            f"{m['load_throughput_mb_s']:8.1f} {m['cpu_time_s']:7.3f} {m['verified']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
