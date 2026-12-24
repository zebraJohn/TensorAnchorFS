"""Phase 0: data-feature measurement to calibrate TensorAnchorFS parameters.

Trains a small Transformer LM, captures model + optimizer checkpoints, and
measures:
  * REF (unchanged tensor) hit rate between adjacent checkpoints
  * XOR-delta vs FULL zstd compressed size ratios (and numeric-delta exactness)
  * tensor size distribution (small / medium / large)
  * duplicate content hashes within a checkpoint
  * real TensorAnchorFS storage savings vs torch.save and torch.save+zstd
  * suggested alpha / K / size thresholds / pack size

Usage:
  python scripts/measure_data_features.py --out results/phase0_measurement.json
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import zstandard  # noqa: E402

from scripts.tiny_model import TinyLM, train_step  # noqa: E402
from tensor_anchor_fs import Config, TensorAnchorFS  # noqa: E402
from tensor_anchor_fs.codec import compress  # noqa: E402
from tensor_anchor_fs.delta import xor_bytes  # noqa: E402
from tensor_anchor_fs.tensors import (  # noqa: E402
    dtype_name,
    encode_structure,
    hash_bytes,
    raw_tensor_bytes_view,
    tensor_content_hash,
)
from tensor_anchor_fs.transforms import apply_transform  # noqa: E402


def flatten_state(state: dict) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for part in ("model", "optimizer"):
        if part not in state:
            continue
        _, flat = encode_structure(state[part])
        for k, v in flat.items():
            out[f"{part}.{k}"] = v
    return out


def bits_from_tensor(t: torch.Tensor) -> bytes:
    return bytes(raw_tensor_bytes_view(t))


def numeric_delta_mismatches(prev: torch.Tensor, cur: torch.Tensor) -> tuple[int, int]:
    """Count elements where prev + (cur - prev) != cur bit-for-bit."""
    if not cur.is_floating_point() or prev.dtype != cur.dtype:
        return 0, 0
    try:
        rec = (prev + (cur - prev)).to(cur.dtype)
    except RuntimeError:
        return 0, 0
    a = rec.reshape(-1).view(torch.uint8).numpy().tobytes()
    b = cur.reshape(-1).view(torch.uint8).numpy().tobytes()
    if a == b:
        return cur.numel(), 0
    # elementwise bit compare
    ab = rec.reshape(-1).contiguous().view(torch.uint8).reshape(-1, cur.element_size())
    bb = cur.reshape(-1).contiguous().view(torch.uint8).reshape(-1, cur.element_size())
    mism = int((ab != bb).any(dim=1).sum().item())
    return cur.numel(), mism


def size_class(nbytes: int, small: int, medium: int) -> str:
    if nbytes < small:
        return "small"
    if nbytes <= medium:
        return "medium"
    return "large"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--delta-alpha", type=float, default=0.7)
    ap.add_argument("--max-chain", type=int, default=5)
    ap.add_argument("--delta-transform", default="byteshuffle", choices=["none", "byteshuffle"])
    ap.add_argument("--full-transform", default="none", choices=["none", "byteshuffle"])
    ap.add_argument("--alpha-grid", default="0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/phase0_measurement.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    gen = torch.Generator(device=device).manual_seed(1234)
    model = TinyLM(
        vocab=args.vocab, d_model=args.d_model, n_layers=args.n_layers, max_seq=args.seq
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    histories: list[dict] = []
    checkpoint_steps: list[int] = []
    baseline_torch_bytes: list[int] = []
    baseline_torch_zstd_bytes: list[int] = []
    save_stats: list[dict] = []

    tmp_dir = tempfile.TemporaryDirectory(prefix="tafs_phase0_")
    cfg = Config(
        enable_dedup=True,
        enable_delta=True,
        delta_alpha=args.delta_alpha,
        max_delta_chain=args.max_chain,
        delta_transform=args.delta_transform,
        full_transform=args.full_transform,
    )
    alpha_grid = sorted({float(x) for x in args.alpha_grid.split(",") if x.strip()})
    fs = TensorAnchorFS(Path(tmp_dir.name) / "store", config=cfg)
    zc = zstandard.ZstdCompressor(level=cfg.compression_level)

    def capture(step: int) -> None:
        model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_sd = copy.deepcopy(optimizer.state_dict())
        state = {"model": model_sd, "optimizer": opt_sd}
        histories.append(state)
        checkpoint_steps.append(step)
        buf = io.BytesIO()
        torch.save(state, buf)
        raw = buf.getvalue()
        baseline_torch_bytes.append(len(raw))
        baseline_torch_zstd_bytes.append(len(zc.compress(raw)))
        st = fs.save_checkpoint(f"ckpt_{len(histories):03d}", model=model, optimizer=optimizer, step=step)
        save_stats.append(
            {
                "checkpoint": st.checkpoint_id,
                "written_records": st.written_records,
                "written_bytes": st.written_bytes,
                "full_count": st.full_count,
                "delta_count": st.delta_count,
                "ref_count": st.ref_count,
                "logical_bytes": st.logical_bytes,
                "elapsed_s": round(st.elapsed, 4),
            }
        )

    capture(0)
    for step in range(1, args.steps + 1):
        train_step(
            model, optimizer, vocab=args.vocab, batch=args.batch, seq=args.seq,
            device=device, generator=gen,
        )
        if step % args.save_every == 0 or step == args.steps:
            capture(step)

    # ---------------- feature measurements over adjacent checkpoints --------
    small_t, medium_t = cfg.small_threshold, cfg.medium_threshold
    transitions = []
    class_tensors = {"small": 0, "medium": 0, "large": 0}
    class_bytes = {"small": 0, "medium": 0, "large": 0}
    dtype_counts: dict[str, int] = {}
    size_list: list[int] = []
    total_num_elems = 0
    total_num_mism = 0
    duplicate_hash_in_ckpt: list[int] = []
    alpha_hits = {a: 0 for a in alpha_grid}
    alpha_est = {a: {"delta_selected": 0, "stored_bytes": 0, "full_bytes": 0} for a in alpha_grid}
    changed_total = 0
    ratio_none_all: list[float] = []
    ratio_tr_all: list[float] = []
    level = cfg.compression_level

    def measure_delta(prev_raw: str | bytes, cur_raw: str | bytes, itemsize: int):
        full = compress(cur_raw, "zstd", level)
        xor_raw = xor_bytes(prev_raw, cur_raw)
        xor_none = compress(xor_raw, "zstd", level)
        if args.delta_transform == "none":
            xor_tr = xor_none
        else:
            xor_tr = compress(
                apply_transform(xor_raw, itemsize, args.delta_transform), "zstd", level
            )
        ratio_tr = len(xor_tr) / len(full) if len(full) else 1.0
        ratio_none = len(xor_none) / len(full) if len(full) else 1.0
        return full, xor_tr, ratio_tr, ratio_none

    for i in range(1, len(histories)):
        prev = flatten_state(histories[i - 1])
        cur = flatten_state(histories[i])
        n = len(cur)
        unchanged = 0
        changed = 0
        delta_chosen = 0
        ratios: list[float] = []
        ratios_none: list[float] = []
        hashes = []
        for key, t_cur in cur.items():
            dtype = dtype_name(t_cur.dtype)
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
            nbytes = t_cur.numel() * t_cur.element_size()
            size_list.append(nbytes)
            cls = size_class(nbytes, small_t, medium_t)
            class_tensors[cls] += 1
            class_bytes[cls] += nbytes
            cur_raw = bits_from_tensor(t_cur)
            h = hash_bytes(cur_raw)
            hashes.append(h)
            t_prev = prev.get(key)
            if t_prev is None or t_prev.dtype != t_cur.dtype or t_prev.shape != t_cur.shape:
                changed += 1
                ratios.append(1.0)
                ratios_none.append(1.0)
                full = compress(cur_raw, "zstd", level)
                for a in alpha_grid:
                    alpha_est[a]["full_bytes"] += len(full)
                    alpha_est[a]["stored_bytes"] += len(full)
                continue
            prev_raw = bits_from_tensor(t_prev)
            if prev_raw == cur_raw:
                unchanged += 1
                continue
            changed += 1
            full, xor_tr, ratio, ratio_none = measure_delta(
                prev_raw, cur_raw, t_cur.element_size()
            )
            ratios.append(ratio)
            ratios_none.append(ratio_none)
            ratio_tr_all.append(ratio)
            ratio_none_all.append(ratio_none)
            for a in alpha_grid:
                alpha_est[a]["full_bytes"] += len(full)
                if ratio < a:
                    alpha_hits[a] += 1
                    alpha_est[a]["delta_selected"] += 1
                    alpha_est[a]["stored_bytes"] += len(xor_tr)
                else:
                    alpha_est[a]["stored_bytes"] += len(full)
            if ratio < args.delta_alpha:
                delta_chosen += 1
            ne, nm = numeric_delta_mismatches(t_prev, t_cur)
            total_num_elems += ne
            total_num_mism += nm
        changed_total += changed
        duplicate_hash_in_ckpt.append(len(hashes) - len(set(hashes)))
        transitions.append(
            {
                "from_step": checkpoint_steps[i - 1],
                "to_step": checkpoint_steps[i],
                "tensors": n,
                "unchanged": unchanged,
                "changed": changed,
                "ref_hit_rate": round(unchanged / n, 4) if n else 0.0,
                "delta_selected": delta_chosen,
                "delta_ratio_median": round(statistics.median(ratios), 4) if ratios else None,
                "delta_ratio_no_transform_median": round(statistics.median(ratios_none), 4)
                if ratios_none
                else None,
                "delta_ratio_p25": round(sorted(ratios)[len(ratios) // 4], 4) if ratios else None,
                "delta_ratio_p75": round(sorted(ratios)[(3 * len(ratios)) // 4], 4) if ratios else None,
            }
        )

    info = fs.storage_info()
    fs.close()
    tmp_dir.cleanup()

    sorted_sizes = sorted(size_list)
    def pct(p: float) -> int:
        if not sorted_sizes:
            return 0
        idx = min(len(sorted_sizes) - 1, int(p * (len(sorted_sizes) - 1)))
        return sorted_sizes[idx]

    median_torch_zstd = statistics.median(baseline_torch_zstd_bytes)
    suggested_pack = 64 * 1024 * 1024
    while suggested_pack < 2 * median_torch_zstd and suggested_pack < 1024 * 1024 * 1024:
        suggested_pack *= 2

    # ---- alpha sweep: delta selection and estimated storage per alpha -----
    alpha_sweep = []
    for a in alpha_grid:
        est = alpha_est[a]
        alpha_sweep.append(
            {
                "alpha": a,
                "delta_selected": est["delta_selected"],
                "delta_selection_rate": round(est["delta_selected"] / max(1, changed_total), 4),
                "estimated_stored_bytes_changed": est["stored_bytes"],
                "estimated_full_zstd_bytes_changed": est["full_bytes"],
                "estimated_ratio_vs_full_zstd": round(
                    est["stored_bytes"] / max(1, est["full_bytes"]), 4
                ),
            }
        )
    recommended_alpha = next(
        (a for a in alpha_grid if alpha_est[a]["delta_selected"] / max(1, changed_total) >= 0.5),
        None,
    )
    if recommended_alpha is None:
        nonzero = [a for a in alpha_grid if alpha_est[a]["delta_selected"] > 0]
        recommended_alpha = max(nonzero) if nonzero else args.delta_alpha

    result = {
        "model": {
            "vocab": args.vocab,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "seq": args.seq,
            "batch": args.batch,
            "train_steps": args.steps,
            "save_every": args.save_every,
            "device": str(device),
            "checkpoint_steps": checkpoint_steps,
        },
        "config_used": cfg.to_dict(),
        "transitions": transitions,
        "ref_hit_rate_overall": round(
            sum(t["unchanged"] for t in transitions) / max(1, sum(t["tensors"] for t in transitions)), 4
        ),
        "delta_selection_rate": round(
            sum(t["delta_selected"] for t in transitions) / max(1, changed_total), 4
        ),
        "alpha_curve": {
            str(a): round(alpha_hits[a] / max(1, changed_total), 4) for a in alpha_hits
        },
        "alpha_sweep": alpha_sweep,
        "transform_comparison": {
            "delta_transform": args.delta_transform,
            "full_transform": args.full_transform,
            "median_delta_ratio_with_transform": round(statistics.median(ratio_tr_all), 4)
            if ratio_tr_all
            else None,
            "median_delta_ratio_without_transform": round(statistics.median(ratio_none_all), 4)
            if ratio_none_all
            else None,
            "changed_tensors_measured": changed_total,
        },
        "numeric_delta_exactness": {
            "elements_compared": total_num_elems,
            "elements_mismatched": total_num_mism,
            "mismatch_pct": round(100.0 * total_num_mism / max(1, total_num_elems), 4),
        },
        "tensor_sizes": {
            "count": len(size_list),
            "bytes_min": sorted_sizes[0] if sorted_sizes else 0,
            "bytes_p25": pct(0.25),
            "bytes_median": pct(0.5),
            "bytes_p75": pct(0.75),
            "bytes_p90": pct(0.9),
            "bytes_max": sorted_sizes[-1] if sorted_sizes else 0,
            "class_tensor_counts": class_tensors,
            "class_tensor_bytes": class_bytes,
            "dtype_counts": dtype_counts,
        },
        "duplicate_content_hashes_in_checkpoint": duplicate_hash_in_ckpt,
        "storage_simulation": {
            "ours_save_stats": save_stats,
            "ours_storage_info": info,
            "ours_stored_bytes": info["stored_bytes"],
            "ours_pack_bytes": info["pack_bytes"],
            "ours_logical_bytes": info["logical_bytes"],
            "baseline_torch_save_bytes": sum(baseline_torch_bytes),
            "baseline_torch_save_zstd_bytes": sum(baseline_torch_zstd_bytes),
            "ours_vs_torch_save_ratio": round(
                info["pack_bytes"] / max(1, sum(baseline_torch_bytes)), 4
            ),
            "ours_vs_torch_save_zstd_ratio": round(
                info["pack_bytes"] / max(1, sum(baseline_torch_zstd_bytes)), 4
            ),
        },
        "suggestions": {
            "delta_alpha": args.delta_alpha,
            "recommended_alpha": recommended_alpha,
            "recommended_alpha_reason": (
                "smallest alpha in grid whose delta selection covers >= 50% of changed tensors"
                if recommended_alpha != args.delta_alpha or alpha_est.get(recommended_alpha, {}).get("delta_selected", 0) > 0
                else "no alpha in grid selects delta; keeping configured delta_alpha"
            ),
            "delta_transform": args.delta_transform,
            "full_transform": args.full_transform,
            "max_delta_chain": args.max_chain,
            "pack_max_size": suggested_pack,
            "small_threshold": cfg.small_threshold,
            "medium_threshold": cfg.medium_threshold,
            "notes": [
                "alpha_sweep: trade delta selection rate against estimated stored bytes and restore-chain overhead",
                "pack_max_size: >= 2x median compressed checkpoint size, clamped to [64MB, 1GB]",
                "small/medium thresholds: bucket by tensor_sizes quantiles if distribution skews",
            ],
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"checkpoints: {len(histories)}  tensors/ckpt: {len(flatten_state(histories[0]))}")
    print(f"REF hit rate overall: {result['ref_hit_rate_overall']}")
    print(f"DELTA selection rate: {result['delta_selection_rate']}  alpha_curve: {result['alpha_curve']}")
    tc = result["transform_comparison"]
    print(f"delta transform {tc['delta_transform']}: median ratio "
          f"{tc['median_delta_ratio_with_transform']} vs no-transform "
          f"{tc['median_delta_ratio_without_transform']}")
    print("alpha_sweep:")
    for row in alpha_sweep:
        print(f"  alpha={row['alpha']:<5} selected={row['delta_selected']:5d} "
              f"({row['delta_selection_rate']*100:5.1f}%)  "
              f"est_ratio_vs_full={row['estimated_ratio_vs_full_zstd']}")
    print(f"recommended_alpha: {recommended_alpha}")
    print(f"numeric-delta bit mismatches: {total_num_mism}/{total_num_elems} "
          f"({result['numeric_delta_exactness']['mismatch_pct']}%)")
    print(f"tensor size classes: {class_tensors}  bytes: {class_bytes}")
    sim = result["storage_simulation"]
    print(f"storage: ours={info['pack_bytes']}  torch.save={sim['baseline_torch_save_bytes']}  "
          f"torch.save+zstd={sim['baseline_torch_save_zstd_bytes']}")
    print(f"ratios: vs torch.save={sim['ours_vs_torch_save_ratio']}  "
          f"vs torch.save+zstd={sim['ours_vs_torch_save_zstd_ratio']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
