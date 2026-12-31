# spargeattention-mars

[中文版](README_CN.md)

## 1. Overview

1. SpargeAttention is a general-purpose, training-free sparse attention acceleration
   method: a mean-pooling + cosine-similarity + top-cdf block-selection pipeline
   automatically skips attention blocks with negligible contribution to the output,
   accelerating language / image / video model inference while preserving accuracy.
2. This repository is its source port to the **Mars HTHPCC (hpcc)** software stack:
   the Python interface face and the block-sparse quantized semantics are preserved,
   and the native kernel is an htcore-native implementation (INT8-QK + FP16-PV, FP32
   accumulation, block-sparse skipping).

> Upstream source: [thu-ml/SpargeAttn](https://github.com/thu-ml/SpargeAttn)
> (Apache-2.0).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 2.0.1 | `main` (default) | verified | Block-sparse quantized attention forward; fused hcTriton quantizer (vendor code kept line-for-line) + natively rewritten htcore kernel; mars/ docs and one-click test suite |
| 2.0.1 | `2.0.1` | verified | Version-line branch at tag `v2.0.1`; single-language English README per version-branch convention |

> Version line and release identity (incl. SDK version) are carried by [AGENTS.md](AGENTS.md),
> tags and wheel version segments; this table records upstream versions only.

## 2. Features

**Supported**:

1. `spargeattn(q, k, v, ...)`: top-cdf block-sparse attention forward (NHD layout,
   fp16/bf16 inputs, head_dim padding for 64<D<128, causal / attention_sink /
   per-head topk / sm_scale / return_lse), semantics aligned with upstream v2.0.1
2. Fused Triton quantizer: block mean-pooling + cosine-similarity block filtering +
   sm_scale baking + per-block INT8 quantization in one kernel (hcTriton backend;
   vendor code kept line-for-line)
3. INT8-QK (per-128-row Q scales / per-64-column K scales) + FP16-PV (FP32
   accumulation) + mask-driven sparse kernel + PV-skip threshold (pvthreshd)
4. GQA (Hq % Hkv == 0); LSE return (Ring-Attention-compatible +inf empty-row
   convention)
5. Reference-kernel defect fixes (docstring contract): conditional return_lse,
   GQA-safe lse_correction, output sliced back to the original head_dim, per-head
   tensor hyperparameters

**Not supported / known limitations**:

1. Forward only; head_dim=128 kernel (D≤64 rejected at runtime, 64<D<128 padded to
   128 then sliced back); NHD layout only (NHD-only assertion); no varlen, no
   backward, no fp8/int4 path (also absent from the reference module face)
2. Fused-quantizer tail block (N % BLK != 0) low-similarity flag is an undefined
   surface (KI-SP08, vendor code kept line-for-line, scoped; public-face output
   stable across the verification grid) — details:
   [mars/docs/KNOWN-ISSUES.md](mars/docs/KNOWN-ISSUES.md)
3. bf16 input yields fp16 output (fp16-PV path, same as the reference)
4. Performance untuned (correctness first); baseline and optimization notes:
   [mars/PERF.md](mars/PERF.md)

## 3. Functionality

1. **Block selection**: mean pooling + cosine similarity + top-cdf decide which
   128×64 Q×K blocks participate (mask-driven).
2. **Fused sparse kernel**: a single kernel computes INT8-quantized QK + FP16 PV
   with FP32 accumulation; masked blocks are skipped entirely, and blocks under the
   PV-skip threshold are skipped without touching the output statistics.
3. **Use case**: block-sparse quantized attention for transformer inference
   (language / image / video), forward only.
4. **Architecture honesty**: the native kernel is an htcore-native rewrite (not a
   vendor binary, not an upstream-PTX port); the vendor reference wheel serves only
   as a target-shape reference, and its native-binary symbol face (current-generation
   Mars GPU architecture only, no other-generation variants) is pinned as a
   regression gate (`mars/tests/test_vendor_so.py`).

Test coverage (real-card verified; four-state lists in [mars/reports/](mars/reports/);
one-click runner `mars/tests/run_all.sh`):

| Coverage class | Coverage | List |
|---|---|---|
| Operators | 7/9 (77.8%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 6/10 (60.0%) | [api-coverage.md](mars/reports/api-coverage.md) |

> CLI / service-API / Web classes are not involved (rows omitted). Supported and
> unsupported items with reasons are listed item-by-item in the list files;
> per-item data and method: [AGENTS.md](AGENTS.md).

## 4. Prompt

Copyable operational prompt (full porting/verification prompt with constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify spargeattention-mars on a Mars HTHPCC real-card machine, in
order; report each step's result and stop on failure:
1. Environment probe: Mars GPU driver and HTHPCC SDK in place (HPCC_PATH);
   torch + hcTriton reusable via PYTHONPATH;
2. Source: clone this repository and enter it;
3. Build: python setup.py bdist_wheel -d dist (cu-bridge chain; env exports in
   mars/QUICK_START.md);
4. Install: pip install --no-index --no-deps dist/spargeattention-*.whl;
5. Run demo and verify: bash mars/tests/run_all.sh (six-step suite) and
   mars/samples/basic_attn/run_demo.py.
```

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200 MAX_JOBS=8 PYTORCH_NVCC=$CUDA_HOME/bin/nvcc
python setup.py bdist_wheel -d dist
```

> Detailed build steps and environment: [mars/QUICK_START.md](mars/QUICK_START.md);
> dependencies in section 8.

## 6. Verification

```bash
bash mars/tests/run_all.sh          # one-click: 6 steps (env/track1/pipeline/API/vendor/oracle)
```

> Detailed verification conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md)
> and [mars/docs/TESTS-USAGE.md](mars/docs/TESTS-USAGE.md); per-item data and
> vendor-deviation attribution: [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

```bash
pip install --no-index --no-deps dist/spargeattention-*.whl
```

```python
from spargeattention import spargeattn
# q/k/v: [B, S, H, D] fp16/bf16, same cuda device, last dim contiguous
out = spargeattn(q, k, v, topk=0.8, is_causal=False)
```

> Demo cases: [mars/samples/README.md](mars/samples/README.md); detailed run
> instructions: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

1. **Hardware**: Mars GPU (HTHPCC-capable).
2. **Software**: HTHPCC SDK ≥ 3.10.2 (with cu-bridge toolchain; exact build version
   in [AGENTS.md](AGENTS.md)); Python ≥ 3.10.
3. **Key dependencies**:

| Dependency | Version | Note |
|---|---|---|
| torch (Mars build) | 2.13 | provided by the platform venv |
| triton (hcTriton) | 3.6 | fused quantizer backend |
| einops / packaging / ninja | latest | Python deps |

Exact pins: [mars/requirements.txt](mars/requirements.txt); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh).

## 9. Release

1. Current release: tag `v2.0.1` — see the [Releases](../../releases) page; the
   release carries the prebuilt wheel attachment (attachment named per the wheel
   version segment).
2. Each version is released as a tag with a prebuilt wheel attachment.
3. License and citation: [LICENSE](LICENSE) (Apache-2.0); if this work helps your
   research, please cite the original paper (bibtex below).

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