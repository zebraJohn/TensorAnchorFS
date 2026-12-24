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
`codec`（`zstd`/`none`）、`delta_alpha`、`max_delta_chain`、`pack_max_size`、
`buffer_flush_size`、`small_threshold`、`medium_threshold`。

## 与 plan.md 的对应

- **提交点**：`Manifest` 自包含（内嵌锚点 + DELTA 基链）→ 临时文件 + fsync + `os.replace`
  原子发布即提交；SQLite 是派生缓存，启动/损坏/落后时从 Manifest 重建；`write.log` 辅助记录。
- **XOR 位差分**：`D = bits(X_t) XOR bits(X_{t-1})`，逐位精确还原（含 ±0/Inf/NaN/subnormal
  /bf16/fp16），链长按张量沿 `base_hash` 计算，达到 `max_delta_chain` 强制 FULL 快照。
- **哈希**：始终对未压缩原始字节计算；零拷贝视图；压缩只作用于物理存储形态（锚点记录 `codec`）。
- **聚合**：大小分组、双缓冲、后台写线程、Packfile 固定容量轮转；崩溃/异常数据成为孤立区，
  由启动扫描/Compaction 回收。
- **FUSE**：未实现（仅 Linux/WSL2 可选，后续扩展）。

## 实验脚本

```bash
# 阶段 0：数据特征测量（校准 alpha/K/阈值/Packfile 容量）
D:/Anaconda/envs/times2d/python.exe scripts/measure_data_features.py --out results/phase0_measurement.json

# 基线与消融实验
D:/Anaconda/envs/times2d/python.exe scripts/benchmark.py --out results/benchmark.json
```

### 阶段 0 实测结论（`results/phase0_measurement.json`，小 Transformer + AdamW，每 10 步保存）

- 相邻 Checkpoint 所有张量均变化且无重复内容：**REF 命中率 ≈ 0%**（去重收益主要来自
  冻结参数/共享权重/重存，而非连续训练步）。
- 数值差分存在位不一致（**11.14% 元素 bit 不匹配**），验证必须用 XOR 位差分。
- `alpha=0.7` 时 DELTA 选中率≈0%（XOR+zstd 压缩比中位数接近 1.0）：在真实训练步长下
  XOR 差分压缩收益有限；若需增量收益，需按数据校准更高 `alpha`、更小保存间隔、更长训练
  （权重趋于稳定）或后续加入字节平面重排（byte-shuffle）预处理。
- 总存储：ours 32.3MB vs torch.save 35.7MB vs torch.save+zstd 32.4MB（≈压缩基线持平）。

### Benchmark 摘要（`results/benchmark.json`，5 个 Checkpoint）

| scheme | bytes | files | write_s | load_s | ok |
|---|---:|---:|---:|---:|---|
| baseline_torch_save | 24,394,995 | 5 | 0.030 | 0.048 | True |
| baseline_torch_save_zstd | 22,167,996 | 5 | 0.093 | 0.064 | True |
| baseline_per_tensor | 24,347,652 | 498 | 0.185 | 1.454 | True |
| baseline_dcp | 29,160,885 | 10 | 0.272 | 0.326 | True |
| ours_A (dedup, 无 delta/聚合) | 22,499,310 | 378 | 1.010 | 1.553 | True |
| ours_B (+delta) | 22,499,303 | 378 | 1.667 | 0.266 | True |
| ours_C (全部开启) | 22,501,685 | 9 | 0.300 | 0.103 | True |
| ours_Cprime (关闭压缩) | 24,648,750 | 9 | 0.209 | 0.084 | True |
| ours_D (关闭去重/增量) | 22,501,686 | 9 | 0.195 | 0.105 | True |

所有方案恢复结果逐位验证通过（verified=True）。`ours_C` 与 `torch.save+zstd` 空间接近；
时间开销主要来自每张量哈希、XOR 判定与 Manifest/SQLite 元数据（后续可并行化优化）。
