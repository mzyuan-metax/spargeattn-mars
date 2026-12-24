# 算子覆盖率清单（ops-coverage，四态）

> 口径：算子 = 本包交付的 GPU/Triton 算子面。覆盖率 =（支持 + 转支持）/（支持 +
> 转支持 + 不支持）；「初判不支持」不计入分母（当前无）。
> 验证方式：Mars GPU 真卡（SDK 3.10.2.6，torch 2.13.1+mars，hcTriton 3.6）；
> 测试代码 `mars/tests/`，一键 `bash mars/tests/run_all.sh`。

**覆盖率：7/9 = 77.8%**（支持 7，不支持 2，初判不支持 0，转支持 0）

## 支持（✅，真卡验证通过）

| # | 算子 | 说明 | 验证方式/结果 |
|---|---|---|---|
| O1 | 融合量化器核 `triton_bmm_pool_sim_simmean_fuse_quant`（均值池化 + 余弦相似度 + sm_scale 烘焙 + per-block INT8 量化一体，hcTriton） | 厂商代码逐行保留 | test_pipeline_ops.py stage A/B/C：池化 maxerr ≤2e-2（fp32 累加对拍）、余弦 flags 全等、int8 值全等 + scales ≤1e-6（4 配置：odd-N/K-like+mean/bf16/单块） |
| O2 | 块选择管线 `get_block_map_meansim_fuse_quant`（pooled-score softmax → top-(topk·nk) ∪ 低相似块 ∪ causal ∪ sink；含 fill_causal_mask / fill_block_map Triton 核） | 厂商代码逐行保留 | test_pipeline_ops.py stage D：mask 与独立 torch 参考全等（topk 0.5/0.8/1.0 × causal × sink × GQA 5 配置）+ 结构性质（sink 列/causal 带/topk=1.0 全保留） |
| O3 | 块稀疏量化注意力内核 `qk_int8_sv_f16_accum_f32_attn`（htcore 原生重写：INT8-QK 16x16x16 MMA + FP32 累加 + FP16-PV + mask 块跳过） | csrc/ 原生实现 | stage E 直绑 vs 精确整数收缩参考 ≤5e-3；test_spargeattn.py 主网格 20 配置 out ≤1.02e-3（门 5e-3）+ LSE ≤1e-6 |
| O4 | PV-skip（pvthreshd 标量阈值，CTA 统一决策） | 本包新增（参照 .so 无源码，实证语义 + 上游 per-block 阈值模式） | 25 vs 1e30 逐位一致（randn 无跳过）；−1e30 → 全跳过 O=0/+inf 无 NaN |
| O5 | GQA 映射（kv_head = bidh/(Hq/Hkv)，Hq%Hkv==0；k_int8/k_scale Hkv 粒度） | 本包实现 | 主网格 GQA 4/4、8/8、4/2 全 PASS；GQA+return_lse（参照崩溃组合）修复后 PASS |
| O6 | causal（bottom-right 逐元素 j ≤ Sk−Sq+i + n_block_max FA2 收敛） | 正确语义（参照缺陷不复制，见 docs/PORT-DIFF.md） | 主网格 causal 配置 + Sq>Sk 空行（O=0/LSE=+inf）全 PASS；oracle causal 归因 PASS |
| O7 | LSE（自然对数、fp32、[B,H,Sq]；空行 +inf 约定） | 参照约定保留 | LSE ≤1e-6（门 2e-3）+ +inf 行模式全对（主网格全配置） |

## 不支持（❌，原因具体）

| # | 项 | 不支持原因 |
|---|---|---|
| O8 | block_map LUT 路径（`block_map_lut_triton`，return_lut=True） | 公开接口固定 return_lut=False（参照模块面契约）；LUT 核代码保留但不被公开路径消费，未纳入验证面 |
| O9 | fp8 / fp4 / int4 量化路径 | 本平台 fp8/fp4 无硬件支持（htcore1600 世代专属）且参照模块面无此路径（范围裁剪；INT8-QK+FP16-PV 全程落在 Mars GPU 规格精度内） |

## 初判不支持（⏳，待深挖）

（无）

## 转支持（⬆️）

（无——参照内核缺陷 1/2/3 为有意偏离而非能力缺口，见 docs/PORT-DIFF.md；
参照 Python 缺陷 4/5/6/7 已修复并纳入支持面验证。）