#!/usr/bin/env python3
"""SpargeAttention-Mars basic demo: block-sparse quantized attention.

Single case: random fp16 inputs -> spargeattn (top-cdf block selection +
INT8-QK/FP16-PV kernel) -> compare against a dense fp32 reference -> write
results to results.json (device names generalized).

Run (Mars GPU real card):
    CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc \
    PYTHONPATH=<hpcc torch venv site-packages> \
    python mars/samples/basic_attn/run_demo.py
"""
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    from spargeattention import spargeattn

    dev = "cuda:0"
    b, s, h, d = 1, 512, 8, 128
    g = torch.Generator(device="cpu").manual_seed(7)
    q = torch.randn(b, s, h, d, generator=g).to(dev).half().contiguous()
    k = torch.randn(b, s, h, d, generator=g).to(dev).half().contiguous()
    v = torch.randn(b, s, h, d, generator=g).to(dev).half().contiguous()

    out = spargeattn(q, k, v, topk=0.8, is_causal=False)

    # dense fp32 reference (informational: block sparsity + INT8 quantization
    # introduce an intrinsic residual)
    from einops import rearrange
    qh = rearrange(q.float(), "... L H D -> ... H L D")
    kh = rearrange(k.float(), "... L H D -> ... H L D")
    vh = rearrange(v.float(), "... L H D -> ... H L D")
    sc = torch.matmul(qh, kh.transpose(-1, -2)) / (d ** 0.5)
    ref = rearrange(torch.matmul(torch.softmax(sc, dim=-1), vh),
                    "... H L D -> ... L H D")
    err = (out.float() - ref).abs().max().item()

    summary = {
        "device": "Mars GPU",
        "inputs": {"batch": b, "seqlen": s, "heads": h, "head_dim": d,
                   "dtype": "float16"},
        "params": {"topk": 0.8, "is_causal": False},
        "output": {"shape": list(out.shape), "dtype": str(out.dtype).split(".")[-1],
                   "finite": bool(torch.isfinite(out).all())},
        "max_abs_err_vs_dense_fp32": err,
        "torch": torch.__version__,
    }
    print(json.dumps(summary, indent=2))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()