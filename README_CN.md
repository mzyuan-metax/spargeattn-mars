# spargeattention-mars

[English](README.md)

## 1. 概述

SpargeAttention 是一种通用、免训练（training-free）的稀疏注意力加速方法：通过
均值池化 + 余弦相似度 + top-cdf 的块选择管线自动跳过对输出贡献可忽略的注意力
块，在保持精度的前提下加速语言/图像/视频各类模型的推理。本仓是其在
**Mars HTHPCC（hpcc）** 软件栈上的源码移植版：Python 接口面与块稀疏量化语义保持
不变，原生内核为 htcore 原生实现（INT8-QK + FP16-PV、FP32 累加、块稀疏跳过）。

> 上游源：[thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)（Apache-2.0）。
> 发布版本线：见 tags 与 [AGENTS.md](AGENTS.md)。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.0.1 | `main`（默认） | 已验证 | 块稀疏量化注意力前向；融合 hcTriton 量化器（厂商代码逐行保留）+ htcore 原生重写内核 |
| 2.0.1 | `2.0.1` | 已验证 | 版本线分支，与 `main` 树一致（同 SHA） |

## 2. 特性

**支持**：
- `spargeattn(q, k, v, ...)`：top-cdf 块稀疏注意力前向（NHD 布局，fp16/bf16 输入，
  64<D<128 自动 padding，causal / attention_sink / per-head topk / sm_scale /
  return_lse），与上游 v2.0.1 语义对齐
- 融合 Triton 量化器：块均值池化 + 余弦相似度块筛选 + sm_scale 烘焙 + per-block
  INT8 量化一体（hcTriton 后端）
- INT8-QK（per-128 行 Q 尺度 / per-64 列 K 尺度）+ FP16-PV（FP32 累加）+
  块掩码驱动稀疏内核 + PV-skip 阈值（pvthreshd）
- GQA（Hq % Hkv == 0）、LSE 返回（Ring-Attention 兼容 +inf 空行约定）
- 参照内核缺陷修复（docstring 契约优先）：return_lse 条件返回、GQA 安全的
  lse_correction、输出切回原始 head_dim、per-head 张量超参

**不支持 / 已知限制**：
- 仅前向；head_dim=128 内核（D≤64 运行时报错，64<D<128 padding）；仅 NHD 布局；
  无 varlen、无反向、无 fp8/int4 路径（参照模块面亦无）
- 性能未调优（正确性优先）；细节见 [AGENTS.md](AGENTS.md)

## 3. 功能

核心能力：面向 transformer 推理的块稀疏量化注意力——块选择（均值池化/余弦相似度/
top-cdf）决定哪些 128×64 Q×K 块参与计算，随后单融合内核完成 INT8 量化 QK +
FP16-PV + FP32 累加，跳过被掩码与阈值跳过的块。

测试覆盖（真卡实测；清单见 [mars/reports/](mars/reports/)，一键 runner
`mars/tests/run_all.sh`）：
- **算子**：7/9 支持（77.8%）——融合量化器各 stage（池化/余弦/INT8）、top-cdf
  块选择、稀疏注意力内核、PV-skip、GQA 映射、bottom-right causal、LSE 约定
- **函数 API**：6/10 支持（60.0%）——spargeattn / 核心 API / 原生绑定 / logger /
  版本 / head_dim padding 契约；HND 布局、varlen、反向、公开 LUT 路径不支持
  （原因逐项在案）

## 4. 提示词

可复制精简提示词（完整版与约束：[mars/PROMPT.md](mars/PROMPT.md)）：

```text
将 thu-ml/SpargeAttn 2.0.1（块稀疏量化注意力）移植到 Mars HTHPCC：Python 模块面
与融合 Triton 量化器按厂商参照逐行保留；原生内核按 htcore 重写（INT8-QK 走
FP16-MMA + FP32 累加 = 精确整数收缩）；真机验证含管线逐环节对拍、参考注意力
对拍、厂商 oracle 偏差归因与契约门控测试；交付 mars/tests/ 一键 runner 与
四态覆盖率清单。
```

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist
```

详细编译步骤与环境见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。

## 6. 验证

```bash
bash mars/tests/run_all.sh          # 一键：六步（env/track1/pipeline/API/vendor/oracle）
```

测试条件：Mars GPU 真卡；torch 2.13 + hcTriton 3.6；合成随机输入（固定种子）。
逐项测试数据与厂商偏差归因见 [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

```bash
pip install --no-index --no-deps dist/spargeattention-*.whl
```

```python
from spargeattention import spargeattn
# q/k/v: [B, S, H, D] fp16/bf16，同一 cuda 设备，末维连续
out = spargeattn(q, k, v, topk=0.8, is_causal=False)
```

Demo 案例：[mars/samples/README.md](mars/samples/README.md)；详细运行说明见
[mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

- **硬件**：Mars GPU（HTHPCC 能力）
- **软件**：HTHPCC SDK ≥ 3.10.2（含 cu-bridge 工具链）；Python ≥ 3.10
- **关键依赖**：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch（Mars 版） | 2.13 | 平台 venv 提供 |
| triton（hcTriton） | 3.6 | 融合量化器后端 |
| einops / packaging / ninja | 最新 | Python 依赖 |

精确版本锁定：[mars/requirements.txt](mars/requirements.txt)；安装脚本：
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见
[Releases](../../releases) 页。许可与引用：[LICENSE](LICENSE)（Apache-2.0）；
若对您的研究有帮助，请引用原始工作（bibtex 见下）。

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