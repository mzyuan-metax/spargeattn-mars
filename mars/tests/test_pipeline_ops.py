"""Block-selection pipeline stage-by-stage verification (ops coverage).

The fused quantizer `triton_bmm_pool_sim_simmean_fuse_quant` (hcTriton, vendor
code kept line-for-line) produces, per block, five artifacts in one kernel:

  stage A  mean pooling        pool = mean(rows of block, fp32 accum) / rows
  stage B  cosine similarity   sim = sum(Gram(L2-normalized rows)) / rows^2
                               > simthreshd1  (per-head threshold)
  stage C  INT8 quantization   scale = max|x*sm_scale|/127 + 1e-7;
                               x_int8 = round-half-away(x*sm_scale / scale)
  stage D  top-cdf selection   pooled-score softmax -> top int(topk*nk)
                               U low-similarity blocks U causal U sink
  stage E  native kernel       htcore-int8-QK/FP16-PV kernel on the quantized
                               inputs + block mask (direct binding call)

Each stage is checked against an independent torch reference on real-card
inputs (Mars GPU). Stage D consumes the quantizer's own pool/sim outputs so a
selection-logic deviation is not confounded with stage A/B noise; stage E is
verified with hand-built quantized inputs against an exact dequantized
reference (exact integer contraction).

Run (Mars GPU real card):
    CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc python mars/tests/test_pipeline_ops.py
"""
import sys

import torch

torch.backends.cuda.matmul.allow_tf32 = False
DEV = "cuda:0"

PASS = FAIL = 0
FAILURES = []


def report(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


def make_hnd(b, h, n, d, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(b, h, n, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    return x


def ref_pool(x, x_mean, bs):
    """Stage A reference: per-block mean pooling (fp32 accum), mean subtracted
    in the input dtype first (the kernel does `x -= x_mean` in fp16/bf16)."""
    B, H, N, D = x.shape
    nb = (N + bs - 1) // bs
    out = torch.empty(B, H, nb, D, device=x.device, dtype=x.dtype)
    for i in range(nb):
        rows = x[:, :, i * bs:min((i + 1) * bs, N), :]
        if x_mean is not None:
            rows = rows - x_mean
        m = rows.shape[2]
        out[:, :, i] = (rows.float().sum(dim=2) / m).to(x.dtype)
    return out


def ref_sim(x, x_mean, bs, simthreshd1):
    """Stage B reference: cosine-similarity block flag.
    score = sum(Gram(xn)) / rows^2 with xn = fp16(L2-normalized fp32 rows);
    sim = score > simthreshd1 (per-head)."""
    B, H, N, D = x.shape
    nb = (N + bs - 1) // bs
    thresh = torch.as_tensor(simthreshd1, device=x.device, dtype=torch.float32)
    if thresh.dim() == 0:
        thresh = thresh.expand(H)
    out = torch.empty(B, H, nb, device=x.device, dtype=torch.bool)
    for i in range(nb):
        rows = x[:, :, i * bs:min((i + 1) * bs, N), :]
        if x_mean is not None:
            rows = rows - x_mean
        m = rows.shape[2]
        xf = rows.float()
        norm = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True))
        xn = (xf / norm).to(torch.float16)
        grams = torch.matmul(xn, xn.transpose(-1, -2))          # fp32 accum
        score = grams.float().sum(dim=(-1, -2)) / (m * m)   # [B, H]
        out[:, :, i] = score > thresh.view(1, H)
    return out


def ref_quant(x, x_mean, bs, sm_scale):
    """Stage C reference: per-block symmetric INT8 quantization with
    round-half-away-from-zero (kernel: v + 0.5*sign(v), truncate)."""
    B, H, N, D = x.shape
    nb = (N + bs - 1) // bs
    q = torch.empty(B, H, N, D, device=x.device, dtype=torch.int8)
    s = torch.empty(B, H, nb, device=x.device, dtype=torch.float32)
    for i in range(nb):
        rows = x[:, :, i * bs:min((i + 1) * bs, N), :]
        if x_mean is not None:
            rows = rows - x_mean
        xf = rows.float() * sm_scale
        scale = xf.abs().amax(dim=(-1, -2), keepdim=True) / 127.0 + 1e-7
        v = xf / scale
        qi = torch.trunc(v + torch.where(v >= 0,
                                         torch.full_like(v, 0.5),
                                         torch.full_like(v, -0.5))).to(torch.int8)
        q[:, :, i * bs:i * bs + rows.shape[2]] = qi
        s[:, :, i] = scale.squeeze(-1).squeeze(-1)
    return q, s


def stage_abcd():
    from spargeattention.triton.meansim_fuse_quant_per_block import (
        get_pool_sim_triton_simmean_fuse_quant,
    )
    print("== stage A/B/C: fused quantizer vs torch refs ==")
    sm_q = 1.0 / (128 ** 0.5)
    for (seed, b, h, n, d, bs, dtype, smooth) in [
        (5, 1, 2, 100, 128, 128, torch.float16, False),   # odd N, Q-like block
        (6, 1, 2, 256, 128, 64, torch.float16, True),     # K-like block + mean
        (7, 2, 4, 200, 128, 64, torch.bfloat16, True),
        (8, 1, 2, 64, 128, 64, torch.float16, False),     # exact one block
    ]:
        x = make_hnd(b, h, n, d, dtype, seed)
        km = x.mean(dim=2, keepdim=True) if smooth else None
        sm = sm_q if bs == 128 else 1.0
        thresh = torch.full((h,), -0.1, device=DEV, dtype=torch.float32)
        pool, sim, qi, sc = get_pool_sim_triton_simmean_fuse_quant(
            x, km, bs, thresh, sm_scale=sm)
        tag = f"seed{seed}_n{n}_bs{bs}_{str(dtype).split('.')[-1]}_smooth{int(smooth)}"
        rp = ref_pool(x, km, bs)
        perr = (pool.float() - rp.float()).abs().max().item()
        report(f"{tag} A mean-pool", perr <= 2e-2, f"maxerr={perr:.6f}")
        # stage B: FULL blocks are compared strictly against the torch
        # reference. TAIL blocks (N % bs != 0) carry an undefined flag in the
        # vendor-kept kernel (masked load without `other` -> undefined-norm
        # rows feed the Gram sum; non-deterministic across invocations —
        # docs/KNOWN-ISSUES.md KI-SP08); they are reported informationally.
        rs = ref_sim(x, km, bs, thresh)
        nfull = n // bs
        mism = int((sim[:, :, :nfull] != rs[:, :, :nfull]).sum()) if nfull else 0
        report(f"{tag} B cosine-sim flags (full blocks)", mism == 0,
               f"mismatches={mism}/{b * h * nfull}")
        if n % bs:
            # Tail-block flags are an undefined surface of the vendor-kept
            # kernel (masked load without `other`; the zero/undefined-norm
            # rows feed the Gram sum) — observed across invocations to be
            # non-deterministic (docs/KNOWN-ISSUES.md KI-SP08). Report them
            # informationally; the GATED tail surface is pool/int8/scales
            # (averaged over valid rows only — checked above/below).
            obs = sim[:, :, nfull:].flatten().tolist()
            print(f"  [INFO] {tag} B tail-block flags (undefined surface, "
                  f"KI-SP08): {obs}")
        rq, rsc = ref_quant(x, km, bs, sm)
        qmis = int((qi != rq).sum())
        serr = (sc - rsc).abs().max().item()
        report(f"{tag} C int8 values", qmis == 0, f"mismatches={qmis}/{qi.numel()}")
        report(f"{tag} C scales", serr <= 1e-6, f"maxerr={serr:.3e}")


def stage_d(topk=0.8, is_causal=False, sink=False, gqa=False):
    """Stage D: top-cdf block selection vs independent torch reference.
    Consumes the quantizer's own pool/sim outputs (isolates selection logic)."""
    from spargeattention.triton.meansim_fuse_quant_per_block import (
        get_block_map_meansim_fuse_quant,
        get_pool_sim_triton_simmean_fuse_quant,
    )

    print(f"== stage D: top-cdf selection (topk={topk} causal={int(is_causal)} "
          f"sink={int(sink)} gqa={int(gqa)}) ==")
    seed = 42
    hq, hkv = (4, 2) if gqa else (4, 4)
    sq, sk = 256, 256
    # make_hnd produces HND [B, H, N, D] — the quantizer's native layout
    qh = make_hnd(1, hq, sq, 128, torch.float16, seed)
    kh = make_hnd(1, hkv, sk, 128, torch.float16, seed + 1)
    sm = 1.0 / (128 ** 0.5)
    km = kh.mean(dim=2, keepdim=True)

    # package pipeline output (HND inputs for the quantizer)
    mask, q_i8, q_sc, k_i8, k_sc = get_block_map_meansim_fuse_quant(
        qh, kh, km=km, BLKQ=128, BLKK=64, simthreshd1=-0.1, topk=topk,
        return_lut=False, attention_sink=sink, is_causal=is_causal, sm_scale=sm)

    # independent reference on the SAME pool/sim artifacts
    pq, sq_b, _, _ = get_pool_sim_triton_simmean_fuse_quant(qh, None, 128,
                        torch.full((hq,), -0.1, device=DEV), sm_scale=sm)
    pk, sk_b, _, _ = get_pool_sim_triton_simmean_fuse_quant(kh, km, 64,
                        torch.full((hkv,), -0.1, device=DEV), sm_scale=1.0)
    nq, nk = mask.shape[2], mask.shape[3]
    if hq != hkv:
        g = hq // hkv
        pk = pk.repeat(1, g, 1, 1)
    score = pq @ pk.transpose(-1, -2) * (128 ** -0.5)
    sk_exp = sk_b.unsqueeze(-2).expand(-1, -1, nq, -1)   # [B, hkv, nq, nk]
    if hq != hkv:
        sk_exp = sk_exp.repeat(1, hq // hkv, 1, 1)
    sq_exp = sq_b.unsqueeze(-1).expand(-1, -1, -1, nk)
    score = score.masked_fill(~sk_exp, -torch.inf)
    if is_causal:
        cm = torch.zeros(nq, nk, dtype=torch.bool, device=DEV)
        for i in range(nq):
            for j in range(nk):
                cm[i, j] = j < (i + 1) * (128 // 64)
        score = score.masked_fill(~cm[None, None], -torch.inf)
    p = torch.softmax(score, dim=-1)
    _, order = torch.sort(p, dim=-1, descending=True)
    B, H, Q, K = score.shape
    tk = torch.full((H,), float(topk), device=DEV)
    nsel = (tk * K).to(torch.int64)                    # [H]
    ref = torch.zeros(B, H, Q, K, dtype=torch.bool, device=DEV)
    ref[~sk_exp] = True
    ref[~sq_exp] = True
    for bi in range(B):
        for hi in range(H):
            for qi_ in range(Q):
                n = max(int(nsel[hi]), 1)
                ref[bi, hi, qi_, order[bi, hi, qi_, :n]] = True
    if is_causal:
        cm = torch.zeros(nq, nk, dtype=torch.bool, device=DEV)
        for i in range(nq):
            for j in range(nk):
                cm[i, j] = j < (i + 1) * (128 // 64)
        ref = ref & cm[None, None]
    if sink:
        ref[:, :, :, 0] = True

    mism = int((mask != ref).sum())
    report(f"selection vs torch-ref (masks)", mism == 0,
           f"mismatches={mism}/{mask.numel()}")
    # structural properties
    if sink:
        report("sink block column all set", bool(mask[:, :, :, 0].all()))
    if is_causal:
        # explicit check: any kept block outside causal band?
        bad = 0
        for i in range(nq):
            for j in range(nk):
                if j >= (i + 1) * 2 and bool(mask[0, :, i, j].any()):
                    bad += 1
        report("causal band respected", bad == 0, f"violations={bad}")
    if topk == 1.0:
        report("topk=1.0 keeps all in-band blocks",
               bool((mask[:, :, :, :] | ~sk_exp).all()))


def stage_e_kernel():
    """Stage E: htcore native kernel via direct binding on hand-built
    quantized inputs vs exact dequantized reference."""
    import sparge_attn_cuda
    from einops import rearrange
    print("== stage E: native kernel direct binding vs exact ref ==")
    seed = 11
    b, h, sq, sk = 1, 2, 128, 128
    g = torch.Generator(device="cpu").manual_seed(seed)
    qf = torch.randint(-127, 128, (b, sq, h, 128), generator=g, dtype=torch.int32)\
        .to(DEV).to(torch.int8).contiguous()
    kf = torch.randint(-127, 128, (b, sk, h, 128), generator=g, dtype=torch.int32)\
        .to(DEV).to(torch.int8).contiguous()
    vf = torch.randn(b, sk, h, 128, generator=g).to(DEV).to(torch.float16).contiguous()
    qs = torch.rand(b, h, 1, generator=g).to(DEV) * 0.01 + 1e-4
    ks = torch.rand(b, h, 2, generator=g).to(DEV) * 0.01 + 1e-4
    mask = torch.ones(b, h, 1, 2, dtype=torch.bool, device=DEV)

    out, lse = sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
        qf, kf, vf, qs, ks, False, mask, torch.tensor([25.0], device=DEV))
    # exact reference (HND work space): integer contraction * per-block
    # scales (Q per 128-row group, K per 64-col group), softmax, PV
    qh = rearrange(qf.float(), "... L H D -> ... H L D")
    kh = rearrange(kf.float(), "... L H D -> ... H L D")
    vh = rearrange(vf.float(), "... L H D -> ... H L D")
    qi = (torch.arange(sq, device=DEV) // 128).clamp(max=0)
    ki = (torch.arange(sk, device=DEV) // 64).clamp(max=1)
    s_int = torch.matmul(qh, rearrange(kh, "... H L D -> ... H D L"))
    s = s_int * qs[:, :, qi].unsqueeze(-1) * ks[:, :, ki].unsqueeze(-2)
    p = torch.softmax(s, dim=-1)
    o_ref = rearrange(torch.matmul(p, vh), "... H L D -> ... L H D")
    lse_ref = torch.logsumexp(s, dim=-1)               # [B,H,Sq]
    oerr = (out.float() - o_ref).abs().max().item()
    lerr = (lse - lse_ref).abs().max().item()
    report("kernel out vs exact-dequant ref", oerr <= 5e-3, f"maxerr={oerr:.6f}")
    report("kernel LSE vs exact-dequant ref", lerr <= 2e-3, f"maxerr={lerr:.6f}")
    report("kernel out dtype fp16", out.dtype == torch.float16, str(out.dtype))

    # partial mask: zeroing K block 1 must drop its contribution
    mask2 = mask.clone()
    mask2[0, 0, 0, 1] = False
    out2, lse2 = sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
        qf, kf, vf, qs, ks, False, mask2, torch.tensor([25.0], device=DEV))
    # mask2 drops K block 1 (columns 64..127) for head 0 only
    keep = torch.ones(s.shape, dtype=torch.bool, device=DEV)
    keep[0, 0, :, 64:] = False             # head 0: drop K block 1
    s2 = torch.where(keep, s, torch.full_like(s, -torch.inf))
    p2 = torch.softmax(s2, dim=-1)
    o2_ref = rearrange(torch.matmul(p2, vh), "... H L D -> ... L H D")
    o2err = (out2.float() - o2_ref).abs().max().item()
    report("mask-block drop honored", o2err <= 5e-3, f"maxerr={o2err:.6f}")


def main():
    print(f"spargeattention-Mars pipeline-ops verification (torch {torch.__version__})")
    stage_abcd()
    stage_d(topk=0.8)
    stage_d(topk=1.0)
    stage_d(topk=0.5, is_causal=True)
    stage_d(topk=0.8, sink=True)
    stage_d(topk=0.8, gqa=True)
    stage_e_kernel()
    print(f"\nTOTAL: PASS={PASS} FAIL={FAIL}")
    if FAILURES:
        print("FAILED:", FAILURES)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()