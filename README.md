# spargeattention-mars

[中文版](README_CN.md)

## 1. Overview

SpargeAttention is a general-purpose, training-free sparse attention acceleration
method: a mean-pooling + cosine-similarity + top-cdf block-selection pipeline
automatically skips attention blocks with negligible contribution to the output,
accelerating language/image/video model inference while preserving accuracy. This
repository is its source port to the **Mars HTHPCC (hpcc)** software stack: the
Python interface face and block-sparse quantized semantics are preserved, and the
native kernel is a native htcore implementation (INT8-QK + FP16-PV, FP32
accumulation, block-sparse skipping).

> Upstream source: [thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)
> (Apache-2.0). Release version line: see tags and [AGENTS.md](AGENTS.md).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 2.0.1 | `main` (default) | verified | Block-sparse quantized attention forward; fused hcTriton quantizer (vendor code kept line-for-line) + natively rewritten htcore kernel |
| 2.0.1 | `2.0.1` | verified | Version-line branch, tree-identical to `main` (same SHA) |

## 2. Features

**Supported**:
- `spargeattn(q, k, v, ...)`: top-cdf block-sparse attention forward (NHD layout,
  fp16/bf16 inputs, head_dim padding for 64<D<128, causal / attention_sink /
  per-head topk / sm_scale / return_lse), semantics aligned with upstream v2.0.1
- Fused Triton quantizer: block mean-pooling + cosine-similarity block filtering
  + sm_scale baking + per-block INT8 quantization in one kernel (hcTriton backend)
- INT8-QK (per-128-row Q scales / per-64-column K scales) + FP16-PV (FP32
  accumulation) + mask-driven sparse kernel + PV-skip threshold (pvthreshd)
- GQA (Hq % Hkv == 0), LSE return (Ring-Attention-compatible +inf empty-row
  convention)
- Reference-kernel defect fixes (docstring contract): conditional return_lse,
  GQA-safe lse_correction, output sliced back to the original head_dim, per-head
  tensor hyperparameters

**Not supported / known limitations**:
- Forward only; head_dim=128 kernel (D≤64 rejected at runtime, 64<D<128 padded);
  NHD layout only; no varlen, no backward, no fp8/int4 path (also absent from the
  reference module face)
- Performance untuned (correctness first); details in [AGENTS.md](AGENTS.md)

## 3. Functionality

Core capability: block-sparse quantized attention for transformer inference —
block selection (mean pooling / cosine similarity / top-cdf) decides which 128×64
Q×K blocks participate, then a single fused kernel computes INT8-quantized QK with
FP16 PV and FP32 accumulation, skipping masked blocks and threshold-skipped
blocks.

Test coverage (real-card verified; lists in [mars/reports/](mars/reports/),
reproducible runner `mars/tests/run_all.sh`):
- **Operators**: 7/9 supported (77.8%) — fused quantizer stages (pooling /
  cosine / INT8), top-cdf block selection, sparse attention kernel, PV-skip, GQA
  mapping, bottom-right causal, LSE convention
- **Function API**: 6/10 supported (60.0%) — spargeattn / core API / native
  binding / logger / version / head_dim padding contract; HND layout, varlen,
  backward, and public LUT path not supported (reasons listed)

## 4. Prompt

Copyable minimal prompt (full version with constraints: [mars/PROMPT.md](mars/PROMPT.md)):

```text
Port thu-ml/SpargeAttn 2.0.1 (block-sparse quantized attention) to Mars HTHPCC:
keep the vendor-reference Python module face and fused Triton quantizer
line-for-line; rewrite the native kernel for htcore (INT8-QK via FP16-MMA +
FP32 accumulation = exact integer contraction); verify on real hardware with
stage-by-stage pipeline checks, reference-attention comparison, vendor-oracle
attribution, and contract-gate tests; deliver mars/tests/ one-click runner and
four-state coverage reports.
```

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist
```

Detailed build steps and environment: [mars/QUICK_START.md](mars/QUICK_START.md);
dependencies in section 8.

## 6. Verification

```bash
bash mars/tests/run_all.sh          # one-click: 6 steps (env/track1/pipeline/API/vendor/oracle)
```

Test conditions: Mars GPU real card; torch 2.13 + hcTriton 3.6; synthetic
seeded inputs. Per-item data and vendor-deviation attribution: [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

```bash
pip install --no-index --no-deps dist/spargeattention-*.whl
```

```python
from spargeattention import spargeattn
# q/k/v: [B, S, H, D] fp16/bf16, same cuda device, last dim contiguous
out = spargeattn(q, k, v, topk=0.8, is_causal=False)
```

Demo cases: [mars/samples/README.md](mars/samples/README.md); detailed run
instructions: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

- **Hardware**: Mars GPU (HTHPCC-capable)
- **Software**: HTHPCC SDK ≥ 3.10.2 (with cu-bridge toolchain); Python ≥ 3.10
- **Key dependencies**:

| Dependency | Version | Note |
|---|---|---|
| torch (Mars build) | 2.13 | provided by the platform venv |
| triton (hcTriton) | 3.6 | fused quantizer backend |
| einops / packaging / ninja | latest | Python deps |

Exact pins: [mars/requirements.txt](mars/requirements.txt); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release

Each version is released as a tag with a prebuilt wheel attachment; see the
[Releases](../../releases) page. License and citation: [LICENSE](LICENSE)
(Apache-2.0); if this work helps your research, please cite the original paper
(bibtex below).

```bibtex
@article{zhang2025spargeattn,
  title={Sparge Attn: Accurate and Training-free Sparse Attention Accelerating Any Model Inference},
  author={Zhang, Jintao and Xiang, Chendong and Huang, Haofeng and Xi, Haocheng and Wei, Jia and Zhu, Jun and Chen, Jianfei},
  journal={arXiv preprint arXiv:2502.18137},
  year={2025}
}
```

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.