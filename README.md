# spargeattention-mars

## 概述

SpargeAttention 是一种通用、免训练（training-free）的稀疏注意力加速方法：通过
均值池化 + 余弦相似度 + top-cdf 的块选择自动跳过对输出贡献小的注意力块，在保持
精度的前提下加速语言/图像/视频各类模型的推理。本仓是其在 Mars HTHPCC（hpcc）
软件栈上的源码移植版：Python 接口面与块稀疏量化语义保持不变，原生内核为
htcore 原生实现（INT8-QK + FP16-PV、FP32 累加、块稀疏跳过）。

> 上游源：[thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)（Apache-2.0）。
> **Mars 版本**：`spargeattention2.0.1-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `spargeattn(q, k, v, ...)`：top-cdf 块稀疏注意力前向（NHD 布局，fp16/bf16 输入，
  head_dim≤128 自动 padding，causal / attention_sink / per-head topk / sm_scale /
  return_lse），与上游 v2.0.1 语义对齐
- 融合 Triton 量化器：块均值池化 + 余弦相似度块筛选 + sm_scale 烘焙 + per-block
  INT8 量化一体（hcTriton 后端）
- INT8-QK（per-128 行 Q 尺度 / per-64 列 K 尺度）+ FP16-PV（FP32 累加）+
  块掩码驱动的稀疏内核 + PV-skip 阈值（pvthreshd）
- GQA（Hq % Hkv == 0）、LSE 返回（Ring-Attention 兼容约定）

**不支持 / 已知限制**：
- 仅前向；head_dim=128 内核（D≤64 运行时报错，64<D<128 padding 后计算）
- 仅 NHD 布局；无 varlen、无反向、无 fp8/int4 路径（上游模块面外亦无）
- 性能未调优（正确性优先）；细节与已知限制见 [AGENTS.md](AGENTS.md)

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.0.1 | 当前版本线：块稀疏量化注意力前向（Mars HTHPCC） |

## 编译

前置条件：Mars HTHPCC SDK（含 cu-bridge 工具链）+ hpcc torch/triton venv +
Python 3.12（完整环境与包装目录见 AGENTS.md）。

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python tests/test_spargeattn.py   # vs 反量化精确稀疏参考
bash tests/run_oracle_grid.sh                            # 厂商参照 wheel 同输入对照
```

测试条件：Mars GPU 真卡；torch 2.13 + hcTriton 3.6；合成随机输入（固定种子）。
逐项测试数据与厂商参照偏差归因见 [AGENTS.md](AGENTS.md)。

## 运行

```bash
pip install --no-index --no-deps dist/spargeattention-*.whl
```

- Demo 案例：

```python
from spargeattention import spargeattn
out = spargeattn(q, k, v, topk=0.8, is_causal=False)   # q/k/v: [B, S, H, D] fp16/bf16
```

- 模型：功能级验证（合成输入）；上游 inference_examples 未随本移植迁移
- 算子性能：未调优（正确性优先），见 AGENTS.md 已知限制

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）；若对您的研究有帮助，请引用原始工作
（bibtex 见下）。

```bibtex
@article{zhang2025spargeattn,
  title={Sparge Attn: Accurate and Training-free Sparse Attention Accelerating Any Model Inference},
  author={Zhang, Jintao and Xiang, Chendong and Huang, Haofeng and Xi, Haocheng and Wei, Jia and Zhu, Jun and Chen, Jianfei},
  journal={arXiv preprint arXiv:2502.18137},
  year={2025}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.