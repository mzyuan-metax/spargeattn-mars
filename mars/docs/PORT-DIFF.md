# PORT-DIFF — 相对上游 / 相对厂商参照的移植差异

## 口径总述

**双轨口径**：Python 层与融合 Triton 量化器以**厂商参照 wheel 模块面为接口契约**
（厂商代码逐行保留）；原生内核为 **htcore 原生重写**（非厂商源码、非上游 PTX 直改）。
上游 thu-ml/SpargeAttn 2.0.1 作语义参照。

## 相对上游 v2.0.1

| 项 | 上游 | 本包 | 原因 |
|---|---|---|---|
| 原生内核 csrc/qattn/（手写 PTX MMA，SM80 32-lane） | 有 | **移除**，以 csrc/ htcore 重写替代 | Mars GPU 执行模型架构性不兼容（64-lane warp、16x16x16 MMA、无 PTX 指令级翻译；同 flash-moba/block-sparse-attn/sageattention 先例结论） |
| csrc/fused/（V 转置/量化融合核） | 有 | 移除（量化在 Python Triton 层完成） | 同上 + 厂商参照模块面契约 |
| spas_sage_attn 五 API（cdfthreshd/block_sparse/fp8-V/sm89/sm90） | 有 | **未移植** | 参照模块面外（范围裁剪） |
| varlen / 反向 | 有 | 未移植 | 参照模块面无 |
| Python 接口面 | spas_sage_attn 系 | **spargeattn / spargeattn_qk_int8_pv_fp16 / qk_int8_sv_f16_accum_f32_attn / logger**（5 模块） | 对齐厂商参照模块面（接口契约） |

## 相对厂商参照 wheel

### 逐行保留（不改）

- 融合 Triton 量化器 `triton_bmm_pool_sim_simmean_fuse_quant`（块均值池化 + 行 L2 归一
  + 余弦 Gram 相似度 + sm_scale 烘焙 + per-block int8 量化一体）——hcTriton 3.6 直接
  编译运行（fp16 tl.dot 128×128×128 / 64×128×64、fp32 tl.sum、运行期 BS_ 分支均正常）。
- 块选择逻辑（pooled-score softmax → top-(topk·nk) ∪ 低相似块 ∪ causal ∪ sink）。
- `spargeattn` 参数/默认值/断言逐项（NHD-only、padding 逻辑、smooth_k、bf16→fp16 V、
  sm_scale 约定、LSE +inf 空行约定、pvthreshd 标量约定）。

### 修复参照缺陷（docstring 契约优先，4 项）

| # | 参照行为 | 本包行为 |
|---|---|---|
| 1 | return_lse=False 仍返回 (out, lse) 元组 | 按 docstring 条件返回 |
| 2 | GQA + return_lse + smooth_k → lse_correction 形状崩溃 | GQA 安全化（repeat_interleave 后再收缩；该值本就未使用） |
| 3 | 64<D<128 输入输出 padding 宽度 128（切回代码被注释） | 输出切回 head_dim_og（docstring 形状承诺） |
| 4 | meansim_fuse_quant_per_block.py 缺 `from torch import Tensor`（per-head 张量超参 NameError） | 补齐 import |

### htcore 原生重写（csrc/，参照无源码）

- Tile：kBlockM=64、kBlockN=64、head_dim=128、4 warps（256 threads）；grid=(ceil(Sq/64), Hq, B)。
- QK^T：SDK cute `HPCC_16x16x16_F32F16F16F32` TiledMMA；int8 值 FP16 精确可表 →
  FP32 累加 = 逐位等价精确整数收缩（零新硬件依赖）。
- softmax：FA2 式 online softmax（fp32、exp2 域）；行归约 Partialreduce64（64-lane warp，
  xor 48/32/16 跨共享同一行的 4 个 lane）。
- smem 48KB/block（<64KB 上限）：plain row-major（正确性优先，未用 swizzle/cp.async）。
- **块稀疏 mask 消费 + pvthreshd PV-skip 为本包新增**（参照 .so 无源码，按 LSE 层析
  实证语义 + 上游 per-block 阈值模式实现）。
- 工具链适配：htcc 无 `__grid_constant__`（参数传值）；`-gencode`/`--expt-*`/
  `--use_fast_math` 拒绝（torch 注入项由 cu-bridge 翻译）。

### 有意偏离（正确语义优先，参照缺陷不复制）

| 项 | 参照（缺陷） | 本包（正确语义） | 证据 |
|---|---|---|---|
| 非 causal 保留集 | 丢末 K 块（mask ∧ k_blk≤nk−2） | 完整 mask | AGENTS.md §5.2.1（LSE 层析 + 8 配置确认运行） |
| causal | Q 块首行界 j<128·q + 对角丢弃 + 部分 CTA 恒空 | bottom-right 逐元素 j ≤ Sk−Sq+i | AGENTS.md §5.2.2（7 候选规则唯一匹配） |
| identity 型 V | ATU trap | 任意 V 正确 | AGENTS.md §5.2.3（本包实测无 trap） |

oracle 网格归因（oracle_attrib.py）：可比 11 配置偏差 100% 归因参照缺陷——
参照 vs 参照语义参考、本包 vs 正确语义参考各自 fp16 噪声级一致（≤1.2e-3）。

## 有意不移植（范围外）

- fp8/fp4/int4 路径（参照模块面亦无；本平台 fp8/fp4 无硬件支持，见 AGENTS.md §2.4）。
- 上游 inference_examples（功能级验证以合成输入覆盖）。