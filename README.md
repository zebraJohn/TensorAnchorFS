# TensorAnchorFS

面向大模型 Checkpoint 的张量锚定聚合存储系统（按 `plan.md` 实现）。用户态 Python 引擎：
内容寻址去重（REF）、XOR 位差分增量（DELTA）、自适应聚合 Packfile、自包含 Manifest 与
SQLite 派生索引、GC/Compaction、崩溃一致性。

## 环境

使用 conda 环境 `times2d`（`D:/Anaconda/envs/times2d/python.exe`，torch 2.11.0+cu128、
zstandard、pytest、sqlite3）。

```bash
D:/Anaconda/envs/times2d/python.exe -m pytest          # 130 passed
```

## 目录结构

```
tensor_anchor_fs/
  engine.py          TensorAnchorFS：save/load/delete/garbage_collect/compact/storage_info，
                     以及 save_checkpoint/load_checkpoint(model, optimizer, scheduler, scaler, extra)
  tensors.py         零拷贝原始字节视图（detach().contiguous().view(uint8)+memoryview）、
                     SHA-256（未压缩原始字节）、嵌套结构编解码
  codec.py           zstd / none 压缩
  delta.py           XOR 位差分（bit-exact 还原）
  transforms.py      byte-shuffle 字节平面重排（压缩前预处理，长度保持、可逆）
  packfile.py        固定容量 Packfile（pack_max_size 轮转）、per-tensor 模式
  aggregator.py      按张量大小分组（64KB / 4MB）、双缓冲 + 后台写线程、批量写入
  manifest.py        自包含 Manifest（内嵌锚点闭环）、checksum、临时文件+fsync+原子 rename
  index_manager.py   SQLite 派生索引（WAL），可随时从 Manifest 重建
  journal.py         journal/write.log（begin/commit/abort，忽略撕裂行）
  gc.py              引用可达性清扫 + Compaction（重写有效记录、原子更新 Manifest、删旧 Pack）
tests/               TDD 测试（基础层 / Packfile+聚合 / Manifest+索引 / 引擎 / DELTA /
                     GC / 崩溃一致性 / 训练接入）
scripts/
  tiny_model.py          小 Transformer LM（阶段 0 与 benchmark 共用）
  measure_data_features.py  阶段 0：数据特征测量
  benchmark.py           基线与消融实验（torch.save / torch.save+zstd / per-tensor / DCP / 消融）
results/             测量与 benchmark 输出（JSON）
```

## 使用示例

```python
from tensor_anchor_fs import Config, TensorAnchorFS

fs = TensorAnchorFS("./TensorAnchorFS")
fs.save("ckpt_001", model.state_dict(), step=100)      # 平面 state_dict
state = fs.load("ckpt_001")
model.load_state_dict(state)

fs.save_checkpoint("ckpt_002", model=model, optimizer=optimizer, scheduler=sched, step=200)
fs.load_checkpoint("ckpt_002", model=model, optimizer=optimizer, scheduler=sched)

print(fs.storage_info())
fs.delete("ckpt_001")
stats = fs.compact()        # 回收已删除/孤立数据占用的 Pack 空间
fs.close()
```

可切换配置（同时用于消融实验）：`enable_dedup`、`enable_delta`、`enable_aggregation`、
`codec`（`zstd`/`none`）、`delta_alpha`、`max_delta_chain`、`delta_transform`
（`byteshuffle`/`none`）、`full_transform`（`none`/`byteshuffle`）、`pack_max_size`、
`buffer_flush_size`、`small_threshold`、`medium_threshold`。锚点记录 `transform` 字段，旧数据库
自动迁移。

## 与 plan.md 的对应

- **提交点**：`Manifest` 自包含（内嵌锚点 + DELTA 基链）→ 临时文件 + fsync + `os.replace`
  原子发布即提交；SQLite 是派生缓存，启动/损坏/落后时从 Manifest 重建；`write.log` 辅助记录。
- **XOR 位差分**：`D = bits(X_t) XOR bits(X_{t-1})`，逐位精确还原（含 ±0/Inf/NaN/subnormal
  /bf16/fp16），链长按张量沿 `base_hash` 计算，达到 `max_delta_chain` 强制 FULL 快照。
- **哈希**：始终对未压缩原始字节计算；零拷贝视图；压缩只作用于物理存储形态（锚点记录 `codec`）。
- **聚合**：大小分组、双缓冲、后台写线程、Packfile 固定容量轮转；崩溃/异常数据成为孤立区，
  由启动扫描/Compaction 回收。
- **并行写路径**：阶段 A 并行哈希（`ThreadPoolExecutor`，hashlib/zstd 释放 GIL）、阶段 C
  并行 FULL/DELTA 规划与压缩（`max_workers` 控制，结果保持输入顺序，布局确定性）；去重查询
  批量加载一次索引哈希集合。
- **FUSE**：未实现（仅 Linux/WSL2 可选，后续扩展）。

## 实验脚本

```bash
# 阶段 0：数据特征测量 + alpha 扫描（校准 alpha/K/阈值/Packfile 容量）
D:/Anaconda/envs/times2d/python.exe scripts/measure_data_features.py \
    --out results/phase0_measurement.json
# 密集保存（每 1 步）场景
D:/Anaconda/envs/times2d/python.exe scripts/measure_data_features.py \
    --steps 40 --save-every 1 --delta-alpha 0.85 --out results/phase0_measurement_every1.json

# 基线与消融实验（可选 --alpha-sweep 0.7,0.8,0.85,0.9）
D:/Anaconda/envs/times2d/python.exe scripts/benchmark.py --out results/benchmark.json
D:/Anaconda/envs/times2d/python.exe scripts/benchmark.py \
    --gap 1 --steps 30 --checkpoints 31 --delta-alpha 0.85 \
    --alpha-sweep 0.7,0.8,0.85,0.9 --out results/benchmark_every1.json
```

### 阶段 0 实测结论（byte-shuffle + alpha 扫描）

每 10 步保存（`results/phase0_measurement.json`）：
- REF 命中率 ≈ 0%（连续训练张量全变化）；数值差分 11.14% 元素 bit 不一致 → 必须 XOR。
- byte-shuffle 把 XOR 差分中位压缩比从 1.0 降到 0.9485；alpha 选中率：0.7→1.3%、
  0.85→24.0%、0.9→35.2%、0.95→44.1%。
- 总存储 ours 32.14MB vs torch.save 35.65MB vs torch.save+zstd 32.42MB（0.991，几近持平）。

每 1 步保存（`results/phase0_measurement_every1.json`，41 个 Checkpoint，alpha=0.85）：
- byte-shuffle 差分中位比 0.907 vs 无变换 0.971；DELTA 选中率 41.3%
  （alpha_sweep: 0.8→27.7%、0.9→48.1%、0.95→64.0%）。
- 总存储 ours 178.77MB vs torch.save 227.04MB vs torch.save+zstd 206.32MB
  （为压缩基线的 **0.8665，节省 13.4%**）。

### Benchmark 摘要

**5 个 Checkpoint、间隔 10 步（`results/benchmark.json`）**

| scheme | bytes | files | write_s | load_s | ok |
|---|---:|---:|---:|---:|---|
| baseline_torch_save | 24,394,995 | 5 | 0.030 | 0.048 | True |
| baseline_torch_save_zstd | 22,167,996 | 5 | 0.109 | 0.069 | True |
| baseline_per_tensor | 24,347,652 | 498 | 0.191 | 1.453 | True |
| baseline_dcp | 29,160,885 | 10 | 0.287 | 0.324 | True |
| ours_A (dedup, 无 delta/聚合) | 22,506,403 | 378 | 1.006 | 1.540 | True |
| ours_B (+delta) | 22,426,929 | 378 | 1.684 | 0.270 | True |
| ours_C (全部开启) | 22,429,342 | 9 | 0.318 | 0.110 | True |
| ours_Cprime (关闭压缩) | 24,659,943 | 9 | 0.217 | 0.090 | True |
| ours_D (关闭去重/增量) | 22,512,876 | 9 | 0.172 | 0.108 | True |

**31 个 Checkpoint、间隔 1 步（`results/benchmark_every1.json`，alpha=0.85 + α 扫描）**

| scheme | bytes | files | write_s | load_s | ok |
|---|---:|---:|---:|---:|---|
| baseline_torch_save | 170,772,525 | 31 | 0.207 | 0.282 | True |
| baseline_torch_save_zstd | 155,149,067 | 31 | 0.677 | 0.435 | True |
| baseline_per_tensor | 170,438,272 | 3540 | 1.393 | 10.317 | True |
| baseline_dcp | 180,797,487 | 62 | 1.526 | 1.938 | True |
| ours_B (+delta，不聚合) | 141,139,649 | 2692 | 17.268 | 3.333 | True |
| ours_C (全部开启, α=0.85) | 141,200,926 | 37 | 3.498 | 2.099 | True |
| ours_C (α=0.7) | 155,276,068 | 37 | 2.814 | 0.879 | True |
| ours_C (α=0.9) | 140,862,591 | 37 | 3.683 | 2.138 | True |
| ours_D (关闭去重/增量) | 157,402,963 | 37 | 1.286 | 0.766 | True |

所有方案恢复结果逐位验证通过（verified=True）。密集保存场景下，byte-shuffle XOR 增量 + 聚合
使 `ours_C(α=0.85)` 空间为压缩基线的 **91.0%**、torch.save 的 82.7%，文件数 37 vs 3540。
并行化后（`results/benchmark_every1_par4.json`，`max_workers=4`）`ours_C` 写入时间由
3.50s 降到 **2.04s（1.7×）**，8 线程约 2.1s（收益饱和）；恢复路径未并行、仍含差分链重建
开销（1.90s vs torch.save+zstd 0.40s），是后续可优化点。
