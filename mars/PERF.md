# PERF — 性能基准与优化台账

> 对照口径：Mars SDK 自带算子库同口径实测为第一基线（HCFLASH 系 flash_attn
> wheel，dense 注意力）+ dense-eager fp16 参考下限。**基线不是上限**：本内核
> 正确性优先未调优，优化空间评估见末节。设备名在产物中泛称化（Mars GPU）。

## 测试条件

- 卡：GPU1（单卡，flock 排队，测前 ht-smi 确认空闲）
- 软件：SDK 3.10.2.6、torch 2.13.1+mars、hcTriton 3.6、flash_attn 2.6.3（HCFLASH 底座）
- 输入：合成随机 fp16，B=1、H=8、D=128，Sq=Sk ∈ {512, 1024, 2048}，causal ∈ {0,1}
- 计时：CUDA events，3 次 warmup + 20 次迭代取中位
- 脚本：[benchmarks/bench_attn.py](benchmarks/bench_attn.py)；原始数据：
  [benchmarks/results/](benchmarks/results/)

## 基线实测（SDK 同口径，2026-12-25 GPU1 真机）

计时 ms（median of 20）；原始数据 [benchmarks/results/bench_20261225.json](benchmarks/results/bench_20261225.json)。

| S | causal | dense-eager (ms) | HCFLASH flash_attn (ms) | sparge topk=0.8 (ms) | sparge topk=1.0 (ms) |
|---|---|---|---|---|---|
| 512 | 0 | 0.08 | 0.04 | 0.49 | 0.56 |
| 512 | 1 | 0.13 | 0.04 | 0.49 | 0.56 |
| 1024 | 0 | 0.12 | 0.07 | 1.06 | 1.48 |
| 1024 | 1 | 0.24 | 0.07 | 0.86 | 1.07 |
| 2048 | 0 | 0.39 | 0.22 | 2.51 | 3.55 |
| 2048 | 1 | 0.73 | 0.14 | 1.89 | 2.41 |

## 块稀疏收益（如实记录）

- **当前实现口径：全 shape 慢于 dense-eager 与 HCFLASH 基线**（sparge/dense
  时间比 0.12–0.39×，即慢 2.6–8.4×）。原因分解：
  1. **固定管线开销主导**：融合 Triton 量化器（池化/余弦/量化/块选择）+ Python
     侧 rearrange/量化物化 + 单绑定 dispatch——短序列（S≤2048）下 FLOPs 节省
     远抵不过管线开销；topk=1.0（无稀疏收益）与 topk=0.8 的差（如 S=2048 c0：
     3.55 vs 2.51 ms）才反映内核内块跳过收益（~1.4×内核级收益）。
  2. **内核未调优**：plain row-major smem（无 swizzle）、无 cp.async/双缓冲、
     标量 gmem 装载、无 split-KV（AGENTS.md 已知限制 2）——htcore1000 上的
     MMA 利用率远低于 HCFLASH 底座内核。
- **结论**：块稀疏的 FLOPs 收益存在（内核级 ~1.4×@topk=0.8），但端到端收益被
  管线开销 + 未调优内核掩盖；**数字为当前实现口径，不是上限**——优化路径见下节，
  长序列（S≫2048，FLOPs 超线性增长）与高稀疏度（低 topk）场景才可能转正。
- 测量条件：GPU1 钉卡、flock 排队、测前 ht-smi 确认空闲、单进程独占。

## 平台特性优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （暂无——正确性优先基线；后续迭代候选：cp.async 双缓冲、swizzled smem、host dispatch tile 配置、split-KV） | — | — | — | — | — | — |

## 基线不是上限（优化空间评估）

当前实现为正确性优先基线（smem 48KB/block plain row-major、无 cp.async、标量
gmem 装载、无 split-KV）。候选优化方向（后续迭代，登记于此防遗忘）：

1. **cp.async + 双缓冲**：K/V 装载流水线化（htcore memcpy_async 支持，
   mars-hpcc-dev-cpp §1.25）；
2. **swizzled smem**：消除 bank conflict（参照上游 SM80 内核的 swizzle 模式，
   按 64-lane 访问模式重排）；
3. **host dispatch tile 配置**：kBlockM/kBlockN 多实例化 + per-shape 表
   （flash-attention-mars 实测范式，前向峰值 +38% 级收益，
   mars-hpcc-gpu-specs host dispatch 调优模式）；
4. **PV-skip 决策前移**：块级 max 预计算，减少无效 PV 迭代；
5. **量化器融合深化**：block-map 产出直入内核（省 Python 侧 rearrange 物化）。

回退条件：任一优化使数值门控（out ≤5e-3 / LSE ≤2e-3）回归失败即回退。