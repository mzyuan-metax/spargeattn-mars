# KNOWN-ISSUES — 已知问题与规避

> 与「不支持项」（能力缺口，见 mars/reports/）分开记录。状态：待深挖 / 已规避 / 已解决。

## KI-SP01 厂商参照内核末 K 块恒丢弃（参照缺陷，本包不复制）

- **现象**：参照 wheel 非 causal 下每个序列最后 64 列 K 无条件不参与计算
  （保留集 = mask ∧ k_blk ≤ nk−2；nk=1 时输出恒 0/+inf）。
- **根因**：参照内核 n_block_max 上界少 1（LSE 层析法唯一命中证据，AGENTS.md §5.2.1）。
- **规避/处置**：本包按正确语义实现（保留集 = 完整 mask）；oracle 网格偏差经
  oracle_attrib.py 归因 100% 归因该参照行为（DEV + ATTRIB PASS）。
- **影响版本**：参照 wheel 2.0.1+mars3.10.2.6torch2.13；本包无此缺陷。
- **是否上游缺陷**：参照内核缺陷（上游 PTX 内核未在此硬件验证同型行为的证据缺失）。
- **状态**：已规避（有意偏离，证据在案）。

## KI-SP02 厂商参照 causal = Q 块首行界 + 部分 Q CTA 恒空（参照缺陷，本包不复制）

- **现象**：is_causal=True 时参照保留集 = mask ∧ (j < 128·q)（对角块整体丢弃、
  Q 块 0 全空）；Sq % 128 ≠ 0 时最后一个部分 CTA 输出整体为空；Sq≠Sk 无干净
  逐元素形式。
- **根因**：参照内核 tile 结构产物（AGENTS.md §5.2.2，7 种候选规则唯一匹配实证）。
- **规避/处置**：本包 bottom-right 逐元素 causal（j ≤ Sk−Sq+i）+ n_block_max FA2
  收敛（正确语义）；oracle causal 网格仅含 Sq==Sk（参照 Sq≠Sk causal 不可锚定）。
- **影响版本**：参照 wheel；本包无此缺陷。
- **状态**：已规避（有意偏离，证据在案）。

## KI-SP03 厂商参照 identity 型 V → ATU trap（参照缺陷，本包不复制）

- **现象**：V=单位阵（含缩放/半零变体）时参照内核 Xnack(0x8) ATU 地址翻译错误 →
  cudaErrorIllegalAddress（全 shape、全 pvthreshd 复现）。
- **规避/处置**：本包内核对任意 V 正确（测试含 identity-V 用例，maxerr 6.1e-5）。
- **状态**：已规避（有意偏离）。

## KI-SP04 head_dim ≤ 64 运行时报错（能力边界，与参照一致）

- **现象**：D≤64 经 padding 逻辑后到绑定报 `headdim must be 128 for spargeattention!`。
- **根因**：内核 head_dim=128 固定（参照同契约）；D>128 Python 报 `Unsupported head_dim`。
- **规避**：调用方保证 D>64（或自行 padding 到 ≥65 且 ≤128 触发 pad-128 路径）。
- **状态**：已定界（契约行为，非缺陷）。

## KI-SP05 性能未调优（正确性优先）

- **现象**：smem 48KB/block、无 cp.async/双缓冲、标量 gmem 装载、无 split-KV。
- **规避**：功能正确性已闭环；性能优化为后续迭代项（基线与收益见 mars/PERF.md）。
- **状态**：待深挖（优化空间评估见 PERF.md「基线不是上限」节）。

## KI-SP06 bf16 输入输出恒 fp16

- **现象**：bf16 输入经 fp16-PV 路径输出 dtype=torch.float16（参照同行为）。
- **状态**：已定界（契约行为）。

## KI-SP08 尾块低相似 flag 为未定义面（厂商保留内核，跨调用不确定）

- **现象**：序列长 N 非块大小整数倍时，尾块（N % BLK != 0）的低相似 flag
  （sim）跨调用不确定（run1 vs run2 对比实证）；同配置的池化/int8/尺度产物
  仍确定且与参考一致（池化只对有效行求均值）。
- **根因**：融合量化器核的尾行装载 `tl.load(..., mask=xmask)` 无 `other`
  （厂商代码逐行保留）；尾行归一化除以零/未定义范数 → 未定义值进入 Gram
  求和 → 阈值比较未定义。
- **影响评估**：公开管线的尾块「低相似强制保留」分支未定义；实测公开面输出
  在整个验证网格内稳定（track1 136/136 含尾块配置双跑位级一致；主网格参考
  对拍全过）——尾块的池化分数有意义（池化仅对有效行），top-cdf 选择通常
  已覆盖尾块，flag 翻转不改变最终 mask。
- **规避/处置**：测试对满块 flag 门控 + 尾块 flag 信息性上报（KI-SP08 注记）；
  不修复（厂商代码逐行保留保真口径）。下游若依赖尾块低相似语义需自测。
- **影响版本**：本包与厂商参照 wheel 同源代码面（同属未定义面）。
- **状态**：已定界（未定义面文档化；测试策略已适配）。

## KI-SP07 仅前向、无 varlen、NHD-only

- **现象**：上游 v2.0.1 的 spas_sage_attn 五 API（cdfthreshd 选择/block_sparse 自定义
  mask/fp8-V Sage2++/sm89/sm90 内核）、varlen、反向未随本移植迁移（参照模块面外）。
- **状态**：已定界（范围裁剪，参照模块面契约）。