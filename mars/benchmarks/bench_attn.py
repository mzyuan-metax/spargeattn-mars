#!/usr/bin/env python3
"""Attention benchmark for spargeattention-mars (Mars HTHPCC port).

Comparison arms at identical shape / dtype / precision / single card:
  1. dense-eager   — torch matmul+softmax fp16 reference (SDK-neutral floor)
  2. hcflash       — flash_attn_func from the SDK's HCFLASH-based flash-attn
                     wheel, when importable (SDK same-caliber baseline)
  3. sparge-attn   — this port, block-sparse INT8-QK/FP16-PV (topk sweep)

Timing: CUDA events, warmup + median of N iterations. Device names are
generalized ("Mars GPU") in the emitted JSON per release red lines.

Run (Mars GPU real card):
    CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc \
    PYTHONPATH=<hpcc torch venv site-packages> \
    python mars/benchmarks/bench_attn.py --out mars/benchmarks/results/bench.json
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

DEV = "cuda:0"


def time_fn(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        stops[i].record()
    torch.cuda.synchronize()
    ts = sorted(starts[i].elapsed_time(stops[i]) for i in range(iters))
    return ts[len(ts) // 2]          # median ms


def dense_eager(q, k, v, causal):
    from einops import rearrange
    qh = rearrange(q, "... L H D -> ... H L D")
    kh = rearrange(k, "... L H D -> ... H L D")
    vh = rearrange(v, "... L H D -> ... H L D")
    sm = 1.0 / (q.size(-1) ** 0.5)

    def run():
        s = torch.matmul(qh, kh.transpose(-1, -2)) * sm
        if causal:
            sq, sk = q.size(1), k.size(1)
            i = torch.arange(sq, device=DEV).unsqueeze(-1)
            j = torch.arange(sk, device=DEV).unsqueeze(0)
            s = s.masked_fill(j > sk - sq + i, -torch.inf)
        p = torch.softmax(s, dim=-1)
        return rearrange(torch.matmul(p, vh), "... H L D -> ... L H D")
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--shapes", type=str, default="512,1024,2048",
                    help="comma-separated (Sq=Sk) lengths")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--topks", type=str, default="0.8,1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    from spargeattention import spargeattn

    hcflash = None
    try:
        from flash_attn import flash_attn_func
        hcflash = flash_attn_func
    except Exception:
        pass

    torch.backends.cuda.matmul.allow_tf32 = False
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    records = []
    for s in [int(x) for x in args.shapes.split(",")]:
        q = torch.randn(args.b, s, args.h, args.d, generator=g).to(DEV).half().contiguous()
        k = torch.randn(args.b, s, args.h, args.d, generator=g).to(DEV).half().contiguous()
        v = torch.randn(args.b, s, args.h, args.d, generator=g).to(DEV).half().contiguous()
        for causal in (False, True):
            row = {
                "seqlen": s, "batch": args.b, "heads": args.h, "head_dim": args.d,
                "dtype": "float16", "causal": causal,
            }
            row["dense_eager_ms"] = time_fn(dense_eager(q, k, v, causal), args.iters)
            if hcflash is not None:
                # HCFLASH expects BSHD (this layout) — same tensors, no copy
                row["hcflash_ms"] = time_fn(
                    lambda: hcflash(q, k, v, causal=causal), args.iters)
            for tk in [float(x) for x in args.topks.split(",")]:
                row[f"sparge_topk{tk}_ms"] = time_fn(
                    lambda: spargeattn(q, k, v, topk=tk, is_causal=causal),
                    args.iters)
            records.append(row)
            print(json.dumps(row))

    meta = {
        "device": "Mars GPU",
        "torch": torch.__version__,
        "hcflash": bool(hcflash is not None),
        "timing": f"cuda events, median of {args.iters} after 3 warmup",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    out = {"meta": meta, "records": records}
    print(json.dumps(meta))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()