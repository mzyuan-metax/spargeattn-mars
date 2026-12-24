# AGENTS.md — spargeattention-mars

> 面向 AI agent 与开发者：本仓库是什么、怎么构建、怎么验证、移植中发现的厂商参照
> 行为细节与证据、适配清单与已知限制。

## 1. 仓库概述

- **项目**：SpargeAttention **2.0.1**（块稀疏量化注意力：均值池化/余弦相似度/top-cdf
  块选择 + INT8-QK + FP16-PV）移植到 **Mars HTHPCC（hpcc）** 栈；上游
  [thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)（Apache-2.0）。
- **目标栈**：Mars HTHPCC，GPU 架构 htcore1000（Mars GPU，64-lane warp、16x16x16
  原生 MMA、64KB smem/block）；SDK 3.10.2.6 + torch 2.13.0+mars + Python 3.12。
- **移植参照**：厂商预编 wheel `spargeattention-2.0.1+mars3.10.2.6torch2.13`
  （仅作**目标形态参照**，非直接使用物）。本包 Python 接口面与其逐模块一致
  （`spargeattn` / `spargeattn_qk_int8_pv_fp16` / `qk_int8_sv_f16_accum_f32_attn`
  单绑定 / logger），原生内核为 htcore 原生重写（非厂商源码、非上游 PTX 直改）。
- **版本线**：`2.0.1+spargeattention2.0.1-hpcc3.10.2.6`（mars 版本标识
  `spargeattention2.0.1-hpcc3.10.2.6`；`SPARGE_LOCAL_VERSION` 可覆盖）。
  注：setuptools 对 local 段做规范化（`-`→`.`），wheel 文件名为
  `...2.0.1+spargeattention2.0.1.hpcc3.10.2.6-...whl`（pip 可解析，已实测）。

## 2. 路线决策与证据

**决策：Triton 量化器（hcTriton，厂商代码逐行保留）+ htcore 原生重写内核。**

1. **厂商参照 wheel 取证四件套**（解包读契约 / `nm -D` 符号形态 / 隔离 venv oracle
   同输入对比 / 边缘语义探针，方法论见 mars-hpcc-offline-build §7.2）：
   - Python 5 模块（~21.7KB）：`spargeattn` 接口（NHD-only 断言 + head_dim  padding
     逻辑）、`spargeattn_qk_int8_pv_fp16`（quantize → block-map → 单绑定）、
     融合 Triton 量化器（`triton_bmm_pool_sim_simmean_fuse_quant`：块均值池化 +
     行 L2 归一 + 余弦 Gram 相似度 + sm_scale 烘焙 + per-block int8 量化一体）、
     块选择（pooled-score softmax → top-(topk·nk) ∪ 低相似块 ∪ causal ∪ sink）、
     logger。
   - 原生 `.so`（1.77MB）：单 pybind `qk_int8_sv_f16_accum_f32_attn`；
     `hcSpargeAttn::Flash_fwd_sparge_params` + `run_sparge` +
     `Flash_fwd_kernel_traits<128,{128,64},64,4,true,true,{half,bf16},false,128,1,...>`
     + `hcFlashAttn::utils::Logger` —— 即厂商基于 flash-attention-mars 类 cute 底座
     + hctlass 的重写（与 sageattention 厂商 wheel 同族范式）；**仅 Arch1000 符号**
     （无 1500/1600 变体）。
2. **上游 v2.0.1 kernel 范式勘察**：`csrc/qattn/` 为手写 PTX MMA 内核
   （SM80 32-lane warp int8 MMA、cp.async 流水线、swizzled smem、LUT 驱动）+
   `csrc/fused/`（V 转置/量化融合核），与目标执行模型（64-lane warp、16x16x16
   MMA、64KB smem、无 PTX 指令级翻译）**架构性不兼容**（同 flash-moba /
   block-sparse-attn / sageattention 先例结论）。上游 Python 面（`spas_sage_attn`
   五 API + LUT 内核）与厂商参照模块面不同构——厂商参照以简化的 `spargeattention`
   单 API 包交付，本包以**厂商参照模块面**为接口契约（上游作语义参照）。
3. **量化路径硬件门控**：与 sageattention-mars 同结论——INT8 值在 FP16 精确可表、
   FP32 累加无舍入 → FP16-MMA + FP32 累加 = 逐位等价的精确整数收缩（本包内核采用，
   零新硬件依赖）。
4. **硬件精度口径**（规格确认）：htcore1000（PCIe 卡）与 htcore1500（OAM 模块）为不同世代。
   htcore1000 规格精度 = FP64/FP32/TF32/FP16/BF16/INT8，且 AWQ/W4A16/GPTQ-INT4 等
   4-bit 量化格式可用（INT4 ✓）；**fp8/fp4 无硬件支持**——只能软件仿真
   （e4m3→fp16 精确转换 + FP16 MMA + FP32 累加，同 sageattention-mars 先例）或按
   htcore1600 世代专属诚实门控，勿期待当前世代原生支持。本包 INT8-QK + FP16-PV
   全程落在支持精度内（int8 源 FP16 精确可表 → FP16 MMA + FP32 累加 = 逐位等价
   整数收缩）；本包不含 int4/fp8/fp4 路径（厂商参照模块面亦无）。

## 3. 内核设计（csrc/）

- **Tile**：kBlockM=64、kBlockN=64、head_dim=128、4 warps（256 threads，warp 沿 M
  堆叠，每 warp 16 行）；grid = (ceil(Sq/64), Hq, B)。
- **块稀疏**：Python 侧产出 mask `[B, Hq, ceil(Sq/128), ceil(Sk/64)]` bool；
  CTA 的 64 行属于唯一 128 行组 `q_block = q_row_base/128`；每 K 块读
  `mask[b,h,q_block,n_block]`，=0 则整块跳过（分子分母均不贡献）。
- **smem**（48KB/block < 64KB 上限）：sQ/sK 为 fp16（int8 源 gmem→smem 装载时精确
  反量化）、sV 为 fp16；plain row-major（正确性优先，未用 swizzle/cp.async）。
- **QK^T**：SDK cute `HPCC_16x16x16_F32F16F16F32` TiledMMA（4 warps）；int8 值
  FP16 精确可表 → FP32 累加 = 精确整数收缩。
- **尺度消费**（自洽）：Q 行每 **128 行组**一个尺度（= Python BLKQ=128 产出）；
  K 列每 **64 列**一个尺度（= Python BLKK=64 产出）；`sm_scale` 已由 Python 量化器
  烘焙进 Q，内核只乘块尺度。
- **softmax**：FA2 式 online softmax（fp32、exp2 域、two-term 防 -inf NaN）；行
  max/sum 用 `Partialreduce64`（xor 48/32/16，跨共享同一行的 4 个 lane）。
- **PV-skip（pvthreshd）**：保留块仍可能整体跳过——当 CTA 内**每一行**满足
  （块行 max − 运行行 max）≤ −pvthreshd 时（块的 softmax 权重全部 ≤ exp(−pvthreshd)
  相对运行最大值，贡献可忽略）。决策 CTA 统一（跨 warp smem 归约），对应上游
  per-block 阈值模式；跳过块不动 m/l/O。pvthreshd 为**标量**（绑定 `.item()`，
  与参照一致；参照对 [H] 张量报 "cannot be converted to Scalar"）。
- **causal**：bottom-right 对齐（`j ≤ Sk − Sq + i`）逐元素施加于每个保留块内 +
  n_block_max 按 FA2 公式收敛（**正确语义**——参照内核的 causal 有缺陷，见 §5.2）。
- **LSE**：自然对数 LSE = `m + log2(l)·ln2`，基于**平滑后**（smooth_k 已烘焙进
  k_int8）且烘焙 sm_scale 的保留 logits；**无有效列的行 → O=0、LSE=+inf**
  （参照约定，本包保留）。
- **GQA**：`kv_head = bidh / (Hq/Hkv)`（要求 Hq % Hkv == 0）；k_int8/k_scale 为
  Hkv 粒度（Python 量化器不 repeat，内核映射）。
- **head_dim**：128 固定（参照同：D≤64 经 padding 逻辑后到绑定报
  `headdim must be 128 for spargeattention!`；D>128 Python 报
  `Unsupported head_dim`；64<D<128 pad 到 128，输出切回原始宽度）。
- **输入布局**：NHD；q_int8/k_int8 为量化器 HND 输出 rearrange 后的**带步长视图**
  （非连续）——绑定只要求末维连续，内核按显式 batch/row/head 步长寻址（与参照
  可接受该布局的行为一致）。

## 4. 构建与验证命令

```bash
# 编译（cu-bridge 链）
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=16 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist

# 真卡验证（隔离 venv；torch/triton 经 PYTHONPATH 复用 hpcc torch venv）
export PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages HPCC_PATH=/opt/hpcc
bash mars/tests/run_all.sh                                 # 一键六步（见 §6 功能测试闭环）
# 分步：
CUDA_VISIBLE_DEVICES=1 python mars/tests/test_spargeattn.py   # 轨 1（vs 反量化精确稀疏参考）
bash mars/tests/run_oracle_grid.sh                           # 轨 2（厂商 oracle + 偏差归因）
```

构建注意：htcc 拒绝 `-gencode`/`--expt-relaxed-constexpr`/`--expt-extended-lambda`/
`--use_fast_math`/`--threads`（setup.py 未使用；torch 自动注入的 sm_80 gencode 与
`--expt-relaxed-constexpr` 由 cu-bridge 翻译）；长构建用 nohup+setsid detach + 日志轮询。

## 5. 厂商参照行为发现（实测证据 — 本移植的语义锚点与缺陷台账）

对厂商参照 wheel（Mars GPU 真卡，隔离 venv `~/venv-sparge-vendor`）做语义逆向
（LSE 层析法：参照输出 LSE vs 全 2^nk 块子集的 logsumexp 匹配，唯一命中误差 1e-6），
以下行为被逐项确认。**其中 1/2 为参照内核的功能性缺陷，本包不复制（正确语义优先，
见 §7「有意偏离」）**。

### 5.1 确认的语义（本包复刻）

1. **尺度产消自洽**：Q 尺度 per-128 行组产出且消费、K 尺度 per-64 列（causal 带内
   LSE 与反量化参考精确一致 ≤1e-6 → 产消粒度与 QK 收缩语义的实证锚点）。
2. **LSE 约定**：自然对数、fp32、`[B,H,Sq]`（HND），基于平滑后 + sm_scale 烘焙的
   保留 logits；无修正项。
3. **空行约定**：无有效列的行 → **O=0、LSE=+inf**（空 mask / causal 空行实测；
   注意与 sageattention-mars 的 −inf 约定不同——本包按 sparge 参照约定 +inf）。
4. **pvthreshd**：标量消费（`.item()`；`[H]` 张量报
   "a Tensor with 4 elements cannot be converted to Scalar"）；randn 输入下默认 25
   与 1e30（永不跳过）**逐位一致**（跳过不触发）；−1e30（恒跳过）→ out=0、
   LSE=+inf、无 NaN。
5. **dtype 流**：bf16 输入 → V 转 fp16 → 输出恒 fp16（实测 dtype=torch.float16）。
6. **head_dim 门控**：D≤64（padding 逻辑后）→ 绑定 RuntimeError
   `headdim must be 128 for spargeattention!`；D>128 → ValueError
   `Unsupported head_dim: {d}`；mask 非 bool → `mask_dtype == torch::kBool` 检查拒绝。
7. **GQA**：Hq % Hkv == 0，`kv_head = bidh/(Hq/Hkv)`；k_int8/k_scale Hkv 粒度。

### 5.2 参照内核缺陷（实证 — 本包不复制，见 §7）

1. **末 K 块恒丢弃（非 causal）**：参照内核 n_block_max 上界少 1——保留集 =
   `mask ∧ (k_blk ≤ nk−2)`，即**每个序列最后 64 列 K 无条件不参与计算**。
   证据：LSE 层析（nk=4：8/8 个 (q_blk,head) 的保留集与 mask 逐块对比，唯一
   缺失块恒为 k_blk=3；匹配误差 1e-6）；确认运行（nk∈{1,2,4,8}、odd seqlen、
   Sq≠Sk、pvthreshd∈{25,1e30} 共 8 配置：vs「末块丢弃语义参考」out ≤4.4e-4，
   vs mask 语义 0.20–1.22；pvthreshd=1e30 下丢弃依旧 → 硬边界非数值跳过）。
   nk=1（S≤64）→ 参照输出恒 0/+inf；nk=2 → 仅 j<64。
2. **causal = Q 块首行界（对角丢弃）+ 部分 Q CTA 恒空**：is_causal=True 时参照行为
   （实证规则）：Q CTA 仅当 `(m_block+1)·128 ≤ Sq` 时才被处理——**Sq % 128 ≠ 0 时
   最后一个部分 CTA 的输出整体为空**（O=0、LSE=+inf）；被处理的 Q 块 q 的保留集 =
   `mask ∧ (j < 128·q)`（**对角块整体丢弃**——Q 块首行减 1 为界；Q 块 0 → 全空；
   块掩码在 causal 带内被遵循——纯规则参考在带内 mask 非全 1 的配置下差 O(1)）。
   与其自身 Python 块选择意图矛盾（`fill_causal_mask` 含对角块）。
   证据：Sq=Sk=256 causal 下 7 种候选逐元素规则对比，唯一匹配
   `mask ∧ j<128·(i//128)`（out 2.5e-4–4.6e-4、lse ≤1e-6、+inf 行模式全对）；
   192×192 causal（部分 CTA）→ 全空（mask 全 1 的 q 块也空 → 部分 CTA 规则）；
   65×65 causal → 全空。**Sq≠Sk 无干净逐元素形式**（最佳候选残差 0.35–0.95；
   +inf 行模式与内容规则互相矛盾——内核内 tile 结构产物）→ 参照 causal 在
   Sq≠Sk 下行为不可作为语义锚点。oracle 网格的 causal 配置仅含 Sq==Sk
   （run_oracle_grid.sh 注明）。
3. **identity 型 V → ATU trap**：V=单位阵（含缩放/半零变体）时
   `flash_fwd_sparge_attn_kernel` Xnack(0x8) ATU 地址翻译错误 →
   cudaErrorIllegalAddress（全 shape、全 pvthreshd 复现；zeros/ones/randn V 正常；
   数据相关、与 mask/pvthreshd 无关）。本包内核对任意 V 正确（已测）。
4. **GQA + return_lse + smooth_k → RuntimeError**：core.py 死代码
   `lse_correction` 计算在 Hq≠Hkv 时形状不匹配崩溃（结果本就未被使用）。
5. **return_lse=False 仍返回 (out, lse) 元组**：代码与 docstring 矛盾
   （docstring 承诺仅 return_lse=True 时返回 lse）。
6. **padding 输出宽度**：64<D<128 输入（如 D=96）→ 输出 `[B,S,H,128]`（切回代码
   `# o = o[..., :head_dim_og]` 被注释）——与 docstring 的形状承诺矛盾。
7. **`from torch import Tensor` 缺失**（meansim_fuse_quant_per_block.py）：
   per-head 张量超参（topk/simthreshd1 为 tensor 时）→ NameError。

## 6. 验证结果（Mars GPU 真卡，SDK 3.10.2.6，torch 2.13.0+mars，hcTriton 3.6）

最终 wheel：`spargeattention-2.0.1+spargeattention2.0.1.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（137731 B，sha256 `1125c4f1446449dfcb7cb19616fd1d4e8352e0650a5e4600c6da5c8c2df06859`）。

### 轨 1：vs torch/fp32 参考（稀疏语义分层门）

`tests/test_spargeattn.py`——**TOTAL 136/136 PASS，stderr 0 字节**（零 HCR/ht 报错）。

参考层：反量化精确**稀疏**参考（与内核同一融合 Triton 量化器产出 mask/int8/尺度，
QK 为精确整数收缩）门 = fp16 计算噪声级；稠密 fp32 参考为信息项（稀疏+量化内禀误差）。

| 维度 | 覆盖 | 结果 |
|---|---|---|
| 主网格 20 配置 | fp16/bf16 × causal × GQA(4/4, 8/8, 4/2) × B{1,2,3} × Sq{63,64,65,100,127,128,192,256,512,1024} × Sq≠Sk{127/129, 256/512, 512/256} × topk{0.3,0.5,0.8,1.0} × attention_sink × return_lse{0,1} | **全 PASS**：out vs 反量化稀疏参考 maxerr ≤1.02e-3（门 5e-3）；LSE ≤1e-6（门 2e-3）；+inf 行模式全对；out vs 稠密 fp32（信息项）非 causal ≤1.20、causal ≤4.09（门 10——causal 残差宽因块选择非 causal 感知，参照设计如此，见 §7） |
| 量化器确定性 | odd Sq/Sk 双跑位级对比（尾块 mask-less load 风险探针） | PASS（位级一致） |
| head_dim 路径 | D=96（pad128→切回 96：宽度+数值）；D=64/32 → 绑定报错；D=256 → ValueError | 全 PASS（d96 数值 maxerr 2.0e-4） |
| GQA + return_lse | 参照崩溃组合（缺陷 4）本包修复后实测 | PASS（maxerr 3.9e-4） |
| per-head topk 张量 | 参照 NameError 组合（缺陷 7）本包修复后实测 | PASS |
| identity 型 V | 参照 ATU trap 组合（缺陷 3）本包实测 | **PASS（无 trap，maxerr 6.1e-5）** |
| 空行约定 | causal Sq>Sk（bottom-right 空行）：O=0、LSE=+inf | PASS |
| pvthreshd 边界 | 25 vs 1e30 位级一致（randn 无跳过）；−1e30 → 全跳过 O=0/+inf | 全 PASS |
| 确定性 | 双跑位级一致 | PASS |
| 绑定门控 | mask 非 bool 拒绝；D=64 报错文案逐字 | PASS |

### 轨 2：vs 厂商 oracle（同 seed 同输入 + 偏差归因）

`tests/run_oracle_grid.sh`（13 配置）+ `tests/oracle_attrib.py`（双侧语义参考归因）。
结果：**可比 11 配置——原始门（5e-3）0 PASS / 11 DEV（预期，参照缺陷所致）；
归因 11/11 PASS**；另 2 配置 **VENDOR-FAIL**（GQA+return_lse 参照崩溃，缺陷 4：
s11 4/2 256×256 c0、s37 8/4 1024×1024 c1）。stderr 0 字节。

归因口径：`vendorref` = 参照实证语义参考（末块丢弃 / mask∧首行界 causal / 部分
CTA 恒空）；`correctref` = 正确稀疏语义参考（完整 mask ∧ bottom-right causal）。
**两侧各自与自身语义参考在 fp16 噪声级一致（≤1.2e-3），且 |本包−参照| ≈
|correctref−vendorref| → 偏差 100% 归因参照缺陷**（out maxerr；LSE 有限项同口径，
+inf 行单独模式比对）：

| 配置 | vendor vs vendorref | 本包 vs correctref | 本包 vs vendor | 归因 |
|---|---|---|---|---|
| s42 256×256 c0 tk0.8 | 3.2e-4 | 2.9e-4 | 0.466 / 0.633 | PASS |
| s42 128×128 c0 tk0.9 | 4.8e-4 | 4.8e-4 | 1.254 / +inf 行 | PASS |
| s7 512×512 B2H8 c0 | 2.6e-4 | 2.0e-4 | 0.465 / 0.389 | PASS |
| s7 256×256 B2H8 c1 | 4.6e-4 | 1.2e-3 | 4.035 / 1.485 | PASS |
| s13 63×63 c0（nk=1） | 0.0 | 3.1e-4 | 1.060 / +inf 行 | PASS |
| s13 65×65 c1（部分 CTA） | 0.0 | 1.1e-3 | 3.119 / +inf 行 | PASS |
| s17 127/129 c0 | 2.7e-4 | 2.7e-4 | 0.279 / 0.099 | PASS |
| s17 256/512 c0 | 2.4e-4 | 2.3e-4 | 0.319 / 0.306 | PASS |
| s23 192×192 B3 c1 tk0.5 | 0.0 | 1.1e-3 | 3.730 / 0.0 | PASS |
| s29 256×256 bf16 c0 | 2.9e-4 | 2.6e-4 | 0.483 / 0.696 | PASS |
| s31 256×256 c0 tk1.0 | 2.7e-4 | 2.3e-4 | 0.739 / 0.620 | PASS |

注：causal 配置的 oracle 仅含 Sq==Sk（参照 Sq≠Sk causal 无干净形式，§5.2.2）；
dump/对比/归因脚本均在仓内（tests/），可在隔离 venv 复跑。

### 功能测试闭环（2026-12-25，mars/tests/ 一键 runner）

`bash mars/tests/run_all.sh`（六步：env_probe / track1 / pipeline_ops /
api_contract / vendor_so / oracle_grid；flock GPU 排队、HPCC_PATH 自动
export、厂商 venv 缺失自动 SKIP；相对路径自检 rc=2 防呆）：

| 步骤 | 内容 | 结果（GPU1 真卡，2026-12-25） |
|---|---|---|
| env_probe | torch/triton/包导入 + 设备冒烟 | PASS |
| track1 | `test_spargeattn.py`（上表轨 1 全量） | **136/136 PASS** |
| pipeline_ops | `test_pipeline_ops.py` 新增：块选择管线逐环节对拍（A 均值池化 fp32 累加 maxerr ≤2e-2 / B 余弦 flags 满块全等 + 尾块未定义面信息上报 KI-SP08 / C int8 值全等 + 尺度 ≤1e-6 / D top-cdf mask vs 独立 torch 参考全等 ×5 配置含 sink/causal/topk=1.0/GQA / E 原生内核直绑 vs 精确整数收缩参考 ≤5e-3 + mask 块丢弃语义） | 全 PASS（尾块 flag 为信息项） |
| api_contract | `test_api_contract.py` 新增：公开 API 面（5 模块可调用面/版本/logger）+ NHD-only 断言 + head_dim padding 契约（D≤64 报错文案逐字/D>128 ValueError/D=96 pad→切回）+ return_lse 条件返回 + 绑定门控（mask bool/pvthreshd 标量/GQA 整除双层/末维连续）+ per-head 张量超参 + smooth_k/sm_scale/sink/causal/quantization_backend 路径 | **35/35 PASS** |
| vendor_so | `test_vendor_so.py` 新增：厂商 .so Arch1000 符号口径（Arch1000 >0、Arch1500/1600 ==0、pybind/run_sparge/Flash_fwd_sparge_params/kernel traits 符号）+ 厂商模块面一致 + 行为探针（fp16 dtype/shape 契约） | **11/11 PASS** |
| oracle_grid | 轨 2 复跑（13 配置） | **DEV(expected)=11 + VENDOR-FAIL=2 + MINE-FAIL=0，归因 11/11 ATTRIB PASS**（与 §6 轨 2 原记录一致） |

**新发现（KI-SP08，已定界）**：融合量化器尾块（N % BLK != 0）低相似 flag 为
未定义面——厂商保留代码 `tl.load(mask=xmask)` 无 `other`，尾行归一化除零/
未定义值进入 Gram 求和，跨调用不确定（run1 vs run2 实证）；同配置池化/
int8/尺度产物仍确定且与参考一致（池化仅对有效行）。公开面输出在整个验证
网格内稳定（track1 含尾块配置双跑位级一致）。不修复（厂商代码逐行保留
保真）；测试对满块 flag 门控 + 尾块信息上报。详见 mars/docs/KNOWN-ISSUES.md。

### 量化门控实测

本包无 fp8/fp4/int4 路径（厂商参照模块面亦无）——硬件精度口径见 §2.4
（INT8/FP16 在 Mars GPU 规格内；fp8/fp4 无硬件支持）。实测门控：head_dim=128 门控
（D≤64 报错文案与参照逐字一致）、mask bool 门控、pvthreshd 标量门控（[H] 张量
拒绝）、GQA 整除门控——全部与参照行为一致（§5.1）。

### 测试覆盖明细（§6A 引用入口）

- 覆盖类别：**算子**（块选择管线逐环节 + 量化注意力内核 + htcore 原生内核）+
  **函数 API**（公开接口面 + 契约门控）。CLI/服务 API/Web 不涉及。
- 四态清单：`mars/reports/ops-coverage.md`（**7/9 = 77.8%**）、
  `mars/reports/api-coverage.md`（**6/10 = 60.0%**）——不支持项原因逐项在案；
  无「初判不支持」/「转支持」项。
- 复现入口：`bash mars/tests/run_all.sh`（一键六步；用法与判读见
  `mars/docs/TESTS-USAGE.md`）。**Runner 可复现门禁**：run_all.sh 及测试代码
  改动后已实跑验证（2026-12-25，GPU1 真卡；相对路径自检 `$HERE/../..` 通过）。

### 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 推送前全树红线 | 本仓工作树（main，含 mars/ 扩展） | 首扫 AUDIT FAIL → 修复后 **AUDIT PASS** | 真命中 2 类：① X 系型号全树 13 处（AGENTS.md 8 / csrc 注释 1 / PORT-DIFF 1 / ops-coverage 1 / test_spargeattn 注释 2——存量 + 新增，§0.6 全仓禁）；② README SDK 版本号 2 处（README/README_CN 的 mars 版本标识行，存量 + 新增，§5.2） | ① 全数改泛称 Mars GPU / 目标执行模型（htcore 架构编号按 §0.6 技术口径保留于 AGENTS/源码）；② 版本标识行移出 README（AGENTS.md §1 承载）；复扫零命中 |

## 7. 适配清单与已知限制

### 适配清单（相对上游 v2.0.1 / 相对厂商参照）

- Python 层：与厂商参照模块面一致（5 模块；`spargeattn` 参数/默认值/断言逐项
  保留；NHD-only、padding 逻辑、smooth_k、bf16→fp16 V、sm_scale 约定同参照）。
  **修复参照缺陷**（docstring 契约优先，全部记录在案）：
  - return_lse 条件返回（参照恒返回元组，缺陷 5）；
  - `lse_correction` GQA 安全化（参照崩溃，缺陷 4；该值本就未使用）；
  - 输出切回 `head_dim_og`（参照返回 padding 宽度，缺陷 6；docstring 形状承诺）；
  - 补 `from torch import Tensor`（参照缺失，缺陷 7）。
- Triton 量化器：厂商代码逐行保留（hcTriton 3.6 直接编译运行：fp16 tl.dot
  128×128×128/64×128×64、fp32 tl.sum、运行期 BS_ 分支均正常）。
- 原生层：htcore 原生重写（sageattention-mars 范式）：64-lane warp 行归约
  （Partialreduce64）、16x16x16 MMA atom、ALayout==CLayout（PV A 操作数免重排）、
  plain row-major smem、无 cp.async、`__grid_constant__` 去除；**块稀疏 + pvthreshd
  为本包新增**（参照无源码，按 §5 实证语义 + 上游 per-block 阈值模式实现）。
- **有意偏离（正确语义优先，缺陷不复制）**：
  - 非 causal：保留集 = 完整 mask（参照丢末 K 块，缺陷 1）；
  - causal：bottom-right 逐元素 `j ≤ Sk−Sq+i`（参照 Q 块首行界 + 对角丢弃 +
    Sq≠Sk 不一致，缺陷 2）；
  - 任意 V 正确（参照 identity 型 V trap，缺陷 3）。
  偏离幅度与归因证据见 §6 轨 2（oracle_attrib.py：参照 vs 参照语义参考、本包 vs
  正确语义参考各自 fp16 噪声级 → 偏离 100% 归因参照缺陷）。
- 未移植（上游多出、参照模块面外）：`spas_sage_attn` 五 API（cdfthreshd 选择、
  block_sparse 自定义 mask、fp8-V Sage2++ 路径、sm89/sm90 内核）、varlen、
  反向。

### 已知限制

1. head_dim=128 固定（D≤64 运行时报错，与参照一致）；仅前向；NHD 内部布局。
2. 性能未调优：smem 48KB/block、无 cp.async/双缓冲、标量 gmem 装载、无 split-KV；
   正确性优先。真机基线实测（SDK 同口径 HCFLASH 对照）：当前实现全 shape 慢于
   dense/HCFLASH 基线（管线固定开销 + 未调优内核；内核级块跳过收益 ~1.4×@topk=0.8）
   ——数字为当前实现口径非上限，优化路径与台账见 `mars/PERF.md`。
3. bf16 输入经 fp16-PV 路径输出 fp16（参照同）。
4. 参照缺陷 1/2/3 属参照内核功能缺陷——若下游依赖参照的（错误）数值行为，
   本包与其输出不同（有意偏离，见上）。

## 8. 工具链缺口速查（本包实测）

- htcc 无 `__grid_constant__`（参数传值）；`-gencode`/`--expt-*`/`--use_fast_math`
  拒绝（torch 注入项由 cu-bridge 翻译）。
- **mars torch H2D 拷贝会重排布局**：`torch.randn(...).to("cuda")` 产出非连续
  permuted 步长（stride 重排）——测试/探针须显式 `.contiguous()` 或直接在目标
  设备构造；否则触发调用方的末维连续断言。
- mars torch 无 `torch.errstate`；`torch.logsumexp` 必须显式 `dim=`。
- hcTriton 3.6：融合量化器（tl.dot fp16 / tl.sum fp32 / 运行期分支 / int8 存储）
  编译运行正常；bf16 tile tl.sum 类操作有已知失败先例（本包量化器全 fp32 累加，
  规避）。
- 带步长 NHD 视图（rearrange 产物）可直接喂绑定（末维连续即可）——内核按显式
  步长寻址，无需 contiguous 化拷贝。

## License

Apache-2.0（继承上游 thu-ml/SpargeAttn v2.0.1）。