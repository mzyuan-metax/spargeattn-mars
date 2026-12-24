"""SpargeAttention-Mars real-card verification (track 1: vs torch/fp32 refs).

Reference layers (sparse semantics — the gate is defined on the SPARSE
computation, not the dense one):
  1. dequantized-exact sparse reference — the same block mask and the same
     int8-quantized Q/K as the kernel (both produced by the package's own fused
     Triton quantizer), dequantized to fp32 with their block scales; the QK
     contraction is the exact integer result (matching the kernel's FP16-MMA +
     FP32-accumulation bit-exactness). Gate: fp16 compute noise (PV-side).
  2. exact dense fp32 reference — informational only: the residual is the
     intrinsic block-sparsity + INT8 quantization error (upstream ships no
     formal numeric test suite to inherit).

Consumption pattern under test (self-consistent): Q scales produced and
consumed per 128-row group (BLKQ=128), K scales per 64-column group (BLKK=64);
sm_scale baked into Q by the quantizer; smooth_k subtracts the K mean before
quantization; LSE = natural-log LSE of the smoothed kept logits; rows without
any valid column report O=0 and LSE=+inf.

Run (Mars GPU, hpcc torch venv):
    CUDA_VISIBLE_DEVICES=0 HPCC_PATH=/opt/hpcc python tests/test_spargeattn.py
"""
import sys

import torch

torch.backends.cuda.matmul.allow_tf32 = False

DEV = "cuda:0"

# tolerance gates (measured noise levels on Mars GPU + margin)
GATE_DEQUANT_OUT = 5e-3    # fp16 PV compute noise vs dequantized-exact reference
GATE_DEQUANT_LSE = 2e-3    # LSE is fp32-accumulated
GATE_EXACT_INFO = 2.0      # informational only: intrinsic sparsity+quant error
GATE_EXACT_INFO_CAUSAL = 10.0  # causal: non-causal-aware block selection widens the residual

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


def make_inputs(b, hq, hkv, sq, sk, d, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(b, sq, hq, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    k = torch.randn(b, sk, hkv, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    v = torch.randn(b, sk, hkv, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    return q, k, v


def sparse_ref(q, k, v, topk, simthreshd1=-0.1, attention_sink=False, is_causal=False,
               sm_scale=None, head_dim_og=None):
    """Dequantized-exact SPARSE reference mirroring spargeattn_qk_int8_pv_fp16:
    same fused quantizer (mask + int8 + scales), same consumption granularity,
    bottom-right elementwise causal, empty rows -> O=0 / LSE=+inf.
    Inputs NHD. Returns (out NHD, lse [B,H,Sq])."""
    from spargeattention.triton.meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant
    from einops import rearrange

    dtype = q.dtype
    if head_dim_og is None:
        head_dim_og = q.size(-1)
    d = head_dim_og
    if d < 64:
        d = 64
    elif 64 < d < 128:
        d = 128
    qq = torch.nn.functional.pad(q, (0, d - head_dim_og)) if d != head_dim_og else q
    kk = torch.nn.functional.pad(k, (0, d - head_dim_og)) if d != head_dim_og else k
    vv = torch.nn.functional.pad(v, (0, d - head_dim_og)) if d != head_dim_og else v
    if dtype == torch.bfloat16:
        vv = vv.to(torch.float16)
    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    qh = rearrange(qq, '... L H D -> ... H L D')
    kh = rearrange(kk, '... L H D -> ... H L D')
    vh = rearrange(vv.float(), '... L H D -> ... H L D')
    km = kk.mean(dim=1, keepdim=True)  # fp16/bf16 mean, like the package

    mask, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(
        qh, kh, km=km, BLKQ=128, BLKK=64, simthreshd1=simthreshd1, topk=topk,
        return_lut=False, attention_sink=attention_sink, sm_scale=sm_scale)

    B, H, Sq, _ = q_int8.shape
    Sk = k_int8.shape[2]
    Hkv = k_int8.shape[1]
    nq, nk = mask.shape[2], mask.shape[3]

    # exact integer QK contraction (fp32 holds int8 products exactly), then
    # per-block scales (Q: 128-row groups, K: 64-col groups); GQA: expand the
    # KV-head quantized tensors/scales to the Q heads first
    qi = (torch.arange(Sq, device=DEV) // 128).clamp(max=nq - 1)
    ki = (torch.arange(Sk, device=DEV) // 64).clamp(max=nk - 1)
    k_int8_e, k_scale_e = k_int8.float(), k_scale
    if H > Hkv:
        k_int8_e = k_int8_e.repeat_interleave(H // Hkv, dim=1)
        k_scale_e = k_scale_e.repeat_interleave(H // Hkv, dim=1)
    s_int = torch.matmul(q_int8.float(), rearrange(k_int8_e, '... H L D -> ... H D L'))
    s = s_int * q_scale[:, :, qi].unsqueeze(-1) * k_scale_e[:, :, ki].unsqueeze(-2)

    # elementwise mask from the block map + bottom-right causal
    m = mask.repeat_interleave(128, dim=2).repeat_interleave(64, dim=3)[:, :, :Sq, :Sk]
    if is_causal:
        i = torch.arange(Sq, device=DEV).unsqueeze(-1)
        j = torch.arange(Sk, device=DEV).unsqueeze(0)
        m = m & (j <= Sk - Sq + i)
    s = s.masked_fill(~m, -float("inf"))
    empty = ~m.any(dim=-1, keepdim=True)
    p = torch.softmax(s, dim=-1)
    p = torch.where(empty, torch.zeros_like(p), p)
    if H > Hkv:
        vh = vh.repeat_interleave(H // Hkv, dim=1)
    o = torch.matmul(p, vh)                      # [B,H,Sq,D]
    lse = torch.logsumexp(s, dim=-1)             # [B,H,Sq]
    lse = torch.where(empty.squeeze(-1), torch.full_like(lse, float("inf")), lse)
    o = rearrange(o, '... H L D -> ... L H D')[..., :head_dim_og]
    return o, lse


def dense_ref(q, k, v, is_causal=False, sm_scale=None):
    """Dense fp32 attention (informational reference). Inputs NHD."""
    from einops import rearrange
    B, Sq, H, D = q.shape
    Sk = k.shape[1]   # NHD: [B, Sk, Hkv, D]
    Hkv = k.shape[2]
    qh = rearrange(q.float(), '... L H D -> ... H L D')
    kh = rearrange(k.float(), '... L H D -> ... H L D')
    vh = rearrange(v.float(), '... L H D -> ... H L D')
    if H > Hkv:
        kh = kh.repeat_interleave(H // Hkv, dim=1)
        vh = vh.repeat_interleave(H // Hkv, dim=1)
    if sm_scale is None:
        sm_scale = 1.0 / (D ** 0.5)
    s = torch.matmul(qh, kh.transpose(-1, -2)) * sm_scale
    if is_causal:
        i = torch.arange(Sq, device=DEV).unsqueeze(-1)
        j = torch.arange(Sk, device=DEV).unsqueeze(0)
        s = s.masked_fill(j > Sk - Sq + i, -float("inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vh)
    return rearrange(o, '... H L D -> ... L H D')


def check_tensor(name, got, ref, gate):
    err = (got.float() - ref.float()).abs().max().item()
    report(name, err <= gate, f"maxerr={err:.6f} (gate {gate:g})")
    return err


def check_tensor_finite(name, got, ref, gate):
    """Max abs diff over finite entries only (+inf rows: inf-inf = nan would
    poison the max; the +inf pattern is checked separately)."""
    d = (got.float() - ref.float()).abs()
    d = d[torch.isfinite(d)]
    err = d.max().item() if d.numel() else 0.0
    report(name, err <= gate, f"maxerr={err:.6f} (gate {gate:g})")
    return err


def run_grid():
    from spargeattention import spargeattn
    print(f"== main grid ==")

    # quantizer determinism gate: the fused kernel loads tail-block rows with a
    # mask and no `other` value — verify double invocation is bit-identical
    # (the grid below rebuilds the mask/quant for the reference; that is only
    # valid if the quantizer is deterministic).
    from spargeattention.triton.meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant
    from einops import rearrange
    q, k, v = make_inputs(1, 4, 4, 100, 200, 128, torch.float16, 5)
    km = k.mean(dim=1, keepdim=True)
    qh = rearrange(q, '... L H D -> ... H L D')
    kh = rearrange(k, '... L H D -> ... H L D')
    r1 = get_block_map_meansim_fuse_quant(qh, kh, km=km, BLKQ=128, BLKK=64,
                                          simthreshd1=-0.1, topk=0.8, return_lut=False,
                                          attention_sink=False, sm_scale=1.0 / (128 ** 0.5))
    r2 = get_block_map_meansim_fuse_quant(qh, kh, km=km, BLKQ=128, BLKK=64,
                                          simthreshd1=-0.1, topk=0.8, return_lut=False,
                                          attention_sink=False, sm_scale=1.0 / (128 ** 0.5))
    det = all(torch.equal(a, b) for a, b in zip(r1, r2))
    report("quantizer determinism (odd Sq/Sk)", det, "" if det else "!! nondeterministic — grid reference invalid")
    # (seed, B, Hq, Hkv, Sq, Sk, dtype, causal, topk, sink, return_lse)
    grid = [
        (42, 1, 4, 4, 128, 128, torch.float16, False, 0.8, False, True),
        (42, 1, 4, 4, 256, 256, torch.float16, False, 0.8, False, True),
        (42, 1, 4, 4, 256, 256, torch.float16, True,  0.8, False, True),
        (7,  2, 8, 8, 512, 512, torch.float16, False, 0.8, False, True),
        (7,  2, 8, 8, 512, 512, torch.float16, True,  0.8, False, True),
        (11, 1, 4, 2, 256, 256, torch.float16, False, 0.8, False, True),   # GQA
        (11, 1, 4, 2, 256, 256, torch.float16, True,  0.8, False, True),   # GQA causal
        (13, 1, 4, 4, 63, 63,  torch.float16, False, 0.8, False, True),    # odd
        (13, 1, 4, 4, 65, 65,  torch.float16, True,  0.8, False, True),
        (17, 1, 4, 4, 100, 200, torch.float16, False, 0.8, False, True),   # odd + Sq!=Sk
        (17, 1, 4, 4, 127, 129, torch.float16, False, 0.8, False, True),
        (19, 1, 4, 4, 256, 512, torch.float16, False, 0.8, False, True),   # Sq<Sk
        (19, 1, 4, 4, 512, 256, torch.float16, False, 0.8, False, True),   # Sq>Sk
        (23, 3, 4, 4, 192, 192, torch.float16, True,  0.5, False, True),   # B3 topk0.5
        (29, 1, 4, 4, 256, 256, torch.bfloat16, False, 0.8, False, True),  # bf16
        (29, 1, 4, 4, 256, 256, torch.bfloat16, True,  0.8, False, True),
        (31, 1, 4, 4, 256, 256, torch.float16, False, 1.0, False, True),   # topk=1 dense-mask
        (37, 1, 8, 4, 1024, 1024, torch.float16, True, 0.8, False, True),  # long causal
        (41, 1, 4, 4, 256, 256, torch.float16, False, 0.3, True, True),    # attention_sink
        (43, 1, 4, 4, 256, 256, torch.float16, False, 0.8, False, False),  # return_lse=False
    ]
    for (seed, b, hq, hkv, sq, sk, dtype, causal, topk, sink, ret_lse) in grid:
        q, k, v = make_inputs(b, hq, hkv, sq, sk, 128, dtype, seed)
        res = spargeattn(q, k, v, topk=topk, attention_sink=sink,
                         is_causal=causal, return_lse=ret_lse)
        tag = f"s{seed}_b{b}_hq{hq}_hkv{hkv}_{sq}x{sk}_{str(dtype).split('.')[-1]}_c{int(causal)}_tk{topk}"
        if ret_lse:
            out, lse = res
            report(f"{tag} ret-tuple", True, f"out={tuple(out.shape)} lse={tuple(lse.shape)}")
        else:
            out = res
            report(f"{tag} single-tensor", isinstance(out, torch.Tensor), f"out={tuple(out.shape)}")
        report(f"{tag} out fp16", out.dtype == torch.float16, f"dtype={out.dtype}")
        ro, rl = sparse_ref(q, k, v, topk=topk, attention_sink=sink, is_causal=causal)
        check_tensor(f"{tag} out-vs-dequant-sparse-ref", out, ro, GATE_DEQUANT_OUT)
        if ret_lse:
            check_tensor_finite(f"{tag} lse-vs-ref", lse, rl, GATE_DEQUANT_LSE)
            inf_match = bool((torch.isinf(lse) == torch.isinf(rl)).all())
            report(f"{tag} lse-inf-pattern", inf_match)
        rd = dense_ref(q, k, v, is_causal=causal)
        derr = (out.float() - rd.float()).abs().max().item()
        # Informational. For causal inputs the block map is produced WITHOUT
        # causal awareness (reference design: the mapper never sees is_causal),
        # so selected blocks may lie outside the causal band while in-band
        # blocks get dropped — the sparse-vs-dense residual is legitimately
        # larger there; use a looser gate for causal configs.
        info_gate = GATE_EXACT_INFO_CAUSAL if causal else GATE_EXACT_INFO
        report(f"{tag} out-vs-dense-fp32 (info)", derr <= info_gate, f"maxerr={derr:.4f}")


def run_edge_cases():
    from spargeattention import spargeattn
    import sparge_attn_cuda
    from spargeattention.triton.meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant
    from einops import rearrange
    print("== edge cases ==")

    # --- head_dim=96: pad to 128, output sliced back to 96 ---
    q, k, v = make_inputs(1, 2, 2, 256, 256, 96, torch.float16, 13)
    out, lse = spargeattn(q, k, v, topk=0.9, return_lse=True)
    report("d96 out width=96", out.shape[-1] == 96, f"shape={tuple(out.shape)}")
    ro, rl = sparse_ref(q, k, v, topk=0.9, head_dim_og=96)
    check_tensor("d96 out-vs-ref", out, ro, GATE_DEQUANT_OUT)

    # --- head_dim<=64: binding rejects (reference behavior) ---
    for d in (64, 32):
        q, k, v = make_inputs(1, 2, 2, 128, 128, d, torch.float16, 13)
        try:
            spargeattn(q, k, v, topk=0.9)
            report(f"d{d} rejects", False, "no exception")
        except RuntimeError as e:
            report(f"d{d} rejects", "headdim must be 128" in str(e), str(e)[:70])

    # --- head_dim>128: ValueError ---
    q, k, v = make_inputs(1, 2, 2, 128, 128, 256, torch.float16, 13)
    try:
        spargeattn(q, k, v, topk=0.9)
        report("d256 ValueError", False, "no exception")
    except ValueError as e:
        report("d256 ValueError", "Unsupported head_dim" in str(e), str(e)[:60])

    # --- GQA + return_lse works (reference crashed here: dead-code shape bug) ---
    q, k, v = make_inputs(2, 8, 2, 256, 256, 128, torch.float16, 31)
    try:
        out, lse = spargeattn(q, k, v, topk=0.8, return_lse=True)
        report("GQA+return_lse", out.shape == (2, 256, 8, 128), f"out={tuple(out.shape)}")
        ro, rl = sparse_ref(q, k, v, topk=0.8)
        check_tensor("GQA+return_lse out-vs-ref", out, ro, GATE_DEQUANT_OUT)
    except Exception as e:
        report("GQA+return_lse", False, f"{type(e).__name__}: {e}")

    # --- per-head topk tensor (reference crashed: missing Tensor import) ---
    q, k, v = make_inputs(1, 4, 4, 256, 256, 128, torch.float16, 42)
    tk = torch.tensor([0.5, 0.6, 0.7, 0.8], device=DEV)
    try:
        out = spargeattn(q, k, v, topk=tk)
        report("per-head topk tensor", isinstance(out, torch.Tensor), f"shape={tuple(out.shape)}")
    except Exception as e:
        report("per-head topk tensor", False, f"{type(e).__name__}: {e}")

    # --- identity V: no trap (reference ATU-trapped on identity-like V) ---
    q, k, v = make_inputs(1, 2, 2, 128, 128, 128, torch.float16, 101)
    # NHD [B,S,H,D] with v[b,s,h,d] = delta(s,d) (same identity per head)
    v_eye = torch.eye(128, device=DEV, dtype=torch.float16)\
        .unsqueeze(0).unsqueeze(2).expand(1, 128, 2, 128).contiguous()
    try:
        out, lse = spargeattn(q, k, v_eye, topk=1.0, return_lse=True)
        torch.cuda.synchronize()
        report("identity-V no-trap", torch.isfinite(out).all().item(), f"max|out|={float(out.float().abs().max()):.4f}")
        ro, rl = sparse_ref(q, k, v_eye, topk=1.0)
        check_tensor("identity-V out-vs-ref", out, ro, GATE_DEQUANT_OUT)
    except Exception as e:
        report("identity-V no-trap", False, f"{type(e).__name__}: {e}")

    # --- empty rows (causal Sq>Sk, bottom-right): O=0, LSE=+inf ---
    q, k, v = make_inputs(1, 4, 4, 512, 256, 128, torch.float16, 43)
    out, lse = spargeattn(q, k, v, topk=0.9, is_causal=True, return_lse=True)
    rows_empty = (torch.arange(512, device=DEV) < 512 - 256)  # rows 0..255 attend j<0
    empty_lse = lse[:, :, rows_empty]
    ok_inf = bool((torch.isinf(empty_lse) & (empty_lse > 0)).all())
    ok_zero = bool((out[:, rows_empty].float().abs().max() == 0))
    report("empty-row O=0/LSE=+inf", ok_inf and ok_zero,
           f"lse+inf={ok_inf} out0={ok_zero}")
    ro, rl = sparse_ref(q, k, v, topk=0.9, is_causal=True)
    check_tensor("causal Sq>Sk out-vs-ref", out, ro, GATE_DEQUANT_OUT)

    # --- pvthreshd boundaries ---
    q, k, v = make_inputs(1, 4, 4, 256, 256, 128, torch.float16, 42)
    o_def, l_def = spargeattn(q, k, v, topk=0.8, return_lse=True)                    # 25 (default)
    o_never, l_never = spargeattn(q, k, v, topk=0.8, pvthreshd=1e30, return_lse=True)
    o_always, l_always = spargeattn(q, k, v, topk=0.8, pvthreshd=-1e30, return_lse=True)
    report("pvthreshd 25 == 1e30 (no-skip on randn)", torch.equal(o_def, o_never) and torch.equal(l_def, l_never),
           f"out-eq={torch.equal(o_def, o_never)}")
    report("pvthreshd -1e30 -> all skipped", bool((o_always.float().abs().max() == 0))
           and bool((torch.isinf(l_always) & (l_always > 0)).all()),
           f"out0={float(o_always.float().abs().max()):.4f} lse+inf={bool((torch.isinf(l_always)&(l_always>0)).all())}")

    # --- determinism (double run bit-identical) ---
    q, k, v = make_inputs(1, 4, 4, 100, 200, 128, torch.float16, 31)
    o1, l1 = spargeattn(q, k, v, topk=0.8, return_lse=True)
    o2, l2 = spargeattn(q, k, v, topk=0.8, return_lse=True)
    report("determinism bit-identical", torch.equal(o1, o2) and torch.equal(l1, l2), "")

    # --- mask dtype gate (binding-level, mirrors reference check) ---
    from spargeattention.triton.meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant
    q, k, v = make_inputs(1, 4, 4, 256, 256, 128, torch.float16, 42)
    sm = 1.0 / (128 ** 0.5)
    km = k.mean(dim=1, keepdim=True)
    mask, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(
        rearrange(q, '... L H D -> ... H L D'), rearrange(k, '... L H D -> ... H L D'),
        km=km, BLKQ=128, BLKK=64, simthreshd1=-0.1, topk=0.8,
        return_lut=False, attention_sink=False, sm_scale=sm)
    qn = rearrange(q_int8, '... H L D -> ... L H D').contiguous()
    kn = rearrange(k_int8, '... H L D -> ... L H D').contiguous()
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            qn, kn, v.contiguous(), q_scale, k_scale, False, mask.int(),
            torch.tensor([25.0], device=DEV))
        report("mask non-bool rejected", False, "no exception")
    except RuntimeError as e:
        report("mask non-bool rejected", "kBool" in str(e), str(e)[:70])

    # --- head_dim gate message (binding-level) ---
    q64 = torch.zeros(1, 128, 2, 64, dtype=torch.int8, device=DEV).contiguous()
    k64 = torch.zeros(1, 128, 2, 64, dtype=torch.int8, device=DEV).contiguous()
    v64 = torch.zeros(1, 128, 2, 64, dtype=torch.float16, device=DEV).contiguous()
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            q64, k64, v64,
            torch.zeros(1, 2, 1, device=DEV), torch.zeros(1, 2, 2, device=DEV),
            False, torch.zeros(1, 2, 1, 2, dtype=torch.bool, device=DEV),
            torch.tensor([25.0], device=DEV))
        report("d64 binding msg", False, "no exception")
    except RuntimeError as e:
        report("d64 binding msg", "headdim must be 128 for spargeattention!" in str(e), str(e)[:70])


def main():
    print(f"spargeattention-Mars track-1 verification (torch {torch.__version__})")
    run_grid()
    run_edge_cases()
    print(f"\nTOTAL: PASS={PASS} FAIL={FAIL}")
    if FAILURES:
        print("FAILED:", FAILURES)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()