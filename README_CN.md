# spargeattention-mars

[English](README.md)

## 1. 概述

1. SpargeAttention 是一种通用、免训练（training-free）的稀疏注意力加速方法：通过
   均值池化 + 余弦相似度 + top-cdf 的块选择管线自动跳过对输出贡献可忽略的注意力
   块，在保持精度的前提下加速语言/图像/视频各类模型的推理。
2. 本仓是其在 **Mars HTHPCC（hpcc）** 软件栈上的源码移植版：Python 接口面与块稀疏
   量化语义保持不变，原生内核为 htcore 原生实现（INT8-QK + FP16-PV、FP32 累加、
   块稀疏跳过）。

> 上游源：[thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)（Apache-2.0）。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.0.1 | `main`（默认） | 已验证 | 块稀疏量化注意力前向；融合 hcTriton 量化器（厂商代码逐行保留）+ htcore 原生重写内核；mars/ 文档与一键测试套件 |
| 2.0.1 | `2.0.1` | 已验证 | tag `v2.0.1` 版本线分支；按版本分支约定单版英文 README |

> 版本线与发布标识（含 SDK 版本）由 [AGENTS.md](AGENTS.md)、tag 与 wheel 版本段承载；
> 本节只记上游版本。

## 2. 特性

**支持**：

1. `spargeattn(q, k, v, ...)`：top-cdf 块稀疏注意力前向（NHD 布局，fp16/bf16 输入，
   64<D<128 自动 padding，causal / attention_sink / per-head topk / sm_scale /
   return_lse），与上游 v2.0.1 语义对齐
2. 融合 Triton 量化器：块均值池化 + 余弦相似度块筛选 + sm_scale 烘焙 + per-block
   INT8 量化一体（hcTriton 后端；厂商代码逐行保留）
3. INT8-QK（per-128 行 Q 尺度 / per-64 列 K 尺度）+ FP16-PV（FP32 累加）+
   块掩码驱动稀疏内核 + PV-skip 阈值（pvthreshd）
4. GQA（Hq % Hkv == 0）；LSE 返回（Ring-Attention 兼容 +inf 空行约定）
5. 参照内核缺陷修复（docstring 契约优先）：return_lse 条件返回、GQA 安全的
   lse_correction、输出切回原始 head_dim、per-head 张量超参

**不支持 / 已知限制**：

1. 仅前向；head_dim=128 内核（D≤64 运行时报错，64<D<128 pad 到 128 后切回）；
   仅 NHD 布局（NHD-only 断言）；无 varlen、无反向、无 fp8/int4 路径（参照模块面
   亦无）
2. 融合量化器尾块（N % BLK != 0）低相似 flag 为未定义面（KI-SP08，厂商代码逐行
   保留、已定界；公开面输出在整个验证网格内稳定）——详见
   [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)
3. bf16 输入输出 fp16（fp16-PV 路径，与参照一致）
4. 性能未调优（正确性优先）；基线与优化台账见 [mars/PERF.md](mars/PERF.md)

## 3. 功能

1. **块选择**：均值池化 + 余弦相似度 + top-cdf 决定哪些 128×64 Q×K 块参与计算
   （mask 驱动）。
2. **融合稀疏内核**：单内核完成 INT8 量化 QK + FP16 PV + FP32 累加；被掩码块整体
   跳过，低于 PV-skip 阈值的块跳过且不动输出统计量。
3. **使用场景**：面向 transformer 推理（语言/图像/视频）的块稀疏量化注意力，仅前向。
4. **架构诚实口径**：原生内核为 htcore 原生重写（非厂商二进制、非上游 PTX 直改）；
   厂商参照 wheel 仅作目标形态参照，其原生二进制符号面（仅当世 Mars GPU 架构，
   无其他世代变体）固化为回归门禁（`mars/tests/test_vendor_so.py`）。

测试覆盖（真卡实测；四态清单见 [mars/reports/](mars/reports/)，一键 runner
`mars/tests/run_all.sh`）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 7/9（77.8%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 6/10（60.0%） | [api-coverage.md](mars/reports/api-coverage.md) |

> 命令行参数/服务 API/Web 类别不涉及（整行不列）。支持/不支持项与原因逐项在清单
> 文件；逐项数据与方法见 [AGENTS.md](AGENTS.md)。

## 4. 提示词

可复制操作提示词（完整移植/验证提示词与约束：[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真卡机器上安装并验证 spargeattention-mars，按序执行、每步报告
结果、失败即止：
1. 环境检测：Mars GPU 驱动与 HTHPCC SDK 在位（HPCC_PATH）；torch + hcTriton 经
   PYTHONPATH 复用；
2. 获取源码：clone 本仓并进入；
3. 编译：python setup.py bdist_wheel -d dist（cu-bridge 链，环境 export 见
   mars/QUICK_START.md）；
4. 安装：pip install --no-index --no-deps dist/spargeattention-*.whl；
5. 运行 Demo 并验证：bash mars/tests/run_all.sh（六步套件）与
   mars/samples/basic_attn/run_demo.py。
```

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist
```

> 详细编译步骤与环境见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh          # 一键：六步（env/track1/pipeline/API/vendor/oracle）
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md) 与
> [mars/docs/TESTS-USAGE.md](mars/docs/TESTS-USAGE.md)；逐项测试数据与厂商偏差归因见
> [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

```bash
pip install --no-index --no-deps dist/spargeattention-*.whl
```

```python
from spargeattention import spargeattn
# q/k/v: [B, S, H, D] fp16/bf16，同一 cuda 设备，末维连续
out = spargeattn(q, k, v, topk=0.8, is_causal=False)
```

> Demo 案例：[mars/samples/README.md](mars/samples/README.md)；详细运行说明见
> [mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

1. **硬件**：Mars GPU（HTHPCC 能力）。
2. **软件**：HTHPCC SDK ≥ 3.10.2（含 cu-bridge 工具链；确切构建版本见
   [AGENTS.md](AGENTS.md)）；Python ≥ 3.10。
3. **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（Mars 版） | 2.13 | 平台 venv 提供 |
| triton（hcTriton） | 3.6 | 融合量化器后端 |
| einops / packaging / ninja | 最新 | Python 依赖 |

精确版本锁定：[mars/requirements.txt](mars/requirements.txt)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

1. 当前发布：tag `v2.0.1`——见 [Releases](../../releases) 页；Release 附预编译
   wheel 附件（附件按 wheel 版本段命名）。
2. 各版本以 tag 发布，预编译 wheel 见附件。
3. 许可与引用：[LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始
   工作（bibtex 见下）。

```bibtex
@article{zhang2025spargeattn,
  title={Sparge Attn: Accurate and Training-free Sparse Attention Accelerating Any Model Inference},
  author={Zhang, Jintao and Xiang, Chendong and Huang, Haofeng and Xi, Haocheng and Wei, Jia and Zhu, Jun and Chen, Jianfei},
  journal={arXiv preprint arXiv:2502.18137},
  year={2025}
}
```

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.