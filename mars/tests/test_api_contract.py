"""Public API surface + contract-gate verification (api coverage).

Covers the spargeattention public API face (vendor-reference module surface):
  - module/callable surface: spargeattn, spargeattn_qk_int8_pv_fp16,
    sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn, logger.mha_log,
    spargeattention.__version__
  - NHD-only assertion (tensor_layout="HND" rejected)
  - head_dim padding contract: D<64 pad->64 (binding rejects with the exact
    reference message), 64<D<128 pad->128 + output sliced back, D>128
    ValueError
  - return_lse contract: False -> single tensor; True -> (out, lse) with
    documented shapes (the reference always returned a tuple; this port
    follows the docstring)
  - input gates: cuda-only, same-device, same-dtype, fp16/bf16-only
  - binding gates: mask bool-only, pvthreshd scalar-only, GQA divisibility,
    head_dim=128 message, last-dim contiguity
  - hyperparameter forms: float and per-head tensor (topk / simthreshd1)
  - smooth_k=False path, custom sm_scale path, attention_sink path

Run (Mars GPU real card):
    CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc python mars/tests/test_api_contract.py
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


def make_nhd(b, sq, hq, d, sk=None, hkv=None, dtype=torch.float16, seed=42):
    sk = sk or sq
    hkv = hkv or hq
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(b, sq, hq, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    k = torch.randn(b, sk, hkv, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    v = torch.randn(b, sk, hkv, d, generator=g, dtype=torch.float32).to(DEV).to(dtype).contiguous()
    return q, k, v


def surface():
    print("== API surface ==")
    import spargeattention
    from spargeattention import spargeattn
    from spargeattention.sparge_attn_interface import spargeattn as sa2, mha_debug_print
    from spargeattention.triton.core import spargeattn_qk_int8_pv_fp16
    from spargeattention.logger import mha_log
    import sparge_attn_cuda

    report("__version__ == 2.0.1", spargeattention.__version__ == "2.0.1",
           spargeattention.__version__)
    report("spargeattn import path consistent", spargeattn is sa2)
    report("core API callable", callable(spargeattn_qk_int8_pv_fp16))
    report("binding callable", hasattr(sparge_attn_cuda, "qk_int8_sv_f16_accum_f32_attn"))
    report("logger callable", callable(mha_log) and callable(mha_debug_print))
    report("mha_debug_print default False", mha_debug_print() is False)
    # logger emits a line without raising
    try:
        mha_log("api-contract probe", level="INF")
        report("mha_log emits", True)
    except Exception as e:
        report("mha_log emits", False, f"{type(e).__name__}: {e}")


def layout_gates():
    from spargeattention import spargeattn
    print("== layout / dtype / device gates ==")
    q, k, v = make_nhd(1, 128, 2, 128)
    try:
        spargeattn(q, k, v, tensor_layout="HND")
        report("HND rejected (NHD-only)", False, "no exception")
    except AssertionError:
        report("HND rejected (NHD-only)", True)
    except Exception as e:
        report("HND rejected (NHD-only)", False, f"{type(e).__name__}: {e}")

    qf = q.float()
    kf = k.float()
    vf = v.float()
    try:
        spargeattn(qf, kf, vf)
        report("fp32 rejected", False, "no exception")
    except AssertionError:
        report("fp32 rejected", True)
    except Exception as e:
        report("fp32 rejected", False, f"{type(e).__name__}: {e}")

    try:
        spargeattn(q, k, v.to(torch.float32))
        report("mixed dtype rejected", False, "no exception")
    except AssertionError:
        report("mixed dtype rejected", True)
    except Exception as e:
        report("mixed dtype rejected", False, f"{type(e).__name__}: {e}")

    qc = q.cpu()
    try:
        spargeattn(qc, k.cpu(), v.cpu())
        report("CPU tensors rejected", False, "no exception")
    except AssertionError:
        report("CPU tensors rejected", True)
    except Exception as e:
        report("CPU tensors rejected", False, f"{type(e).__name__}: {e}")


def head_dim_contract():
    from spargeattention import spargeattn
    import sparge_attn_cuda
    print("== head_dim padding contract ==")
    # D=96: pad to 128, compute, slice back to 96 (width + values)
    q, k, v = make_nhd(1, 256, 2, 96, seed=13)
    out, lse = spargeattn(q, k, v, topk=0.9, return_lse=True)
    report("d96 output width 96", out.shape[-1] == 96, f"shape={tuple(out.shape)}")
    report("d96 lse shape", lse.shape == (1, 2, 256), f"shape={tuple(lse.shape)}")
    report("d96 out finite", bool(torch.isfinite(out).all()))

    # D<=64: binding rejects with the reference message
    for d in (64, 32):
        q, k, v = make_nhd(1, 128, 2, d, seed=13)
        try:
            spargeattn(q, k, v, topk=0.9)
            report(f"d{d} rejected", False, "no exception")
        except RuntimeError as e:
            report(f"d{d} rejected (msg)", "headdim must be 128 for spargeattention!" in str(e),
                   str(e)[:70])

    # D>128: ValueError
    q, k, v = make_nhd(1, 128, 2, 256, seed=13)
    try:
        spargeattn(q, k, v, topk=0.9)
        report("d256 ValueError", False, "no exception")
    except ValueError as e:
        report("d256 ValueError (msg)", "Unsupported head_dim" in str(e), str(e)[:60])

    # binding-level: last-dim contiguity required. Build [1,128,2,128] views
    # whose LAST-dim stride != 1 (transpose of a [1,128,128,2] base keeps the
    # head_dim=128 shape while breaking last-dim contiguity).
    qi = torch.zeros(1, 128, 128, 2, dtype=torch.int8, device=DEV).transpose(2, 3)
    ki = torch.zeros(1, 128, 128, 2, dtype=torch.int8, device=DEV).transpose(2, 3)
    vi = torch.zeros(1, 128, 128, 2, dtype=torch.float16, device=DEV).transpose(2, 3)
    qs = torch.zeros(1, 2, 1, device=DEV)
    ks = torch.zeros(1, 2, 2, device=DEV)
    m = torch.zeros(1, 2, 1, 2, dtype=torch.bool, device=DEV)
    pv = torch.tensor([25.0], device=DEV)
    assert qi.stride(3) != 1 and qi.size(3) == 128
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            qi, ki, vi, qs, ks, False, m, pv)
        report("non-contiguous last dim rejected", False, "no exception")
    except RuntimeError as e:
        report("non-contiguous last dim rejected", "contiguous" in str(e).lower(), str(e)[:70])


def return_lse_contract():
    from spargeattention import spargeattn
    print("== return_lse contract ==")
    q, k, v = make_nhd(2, 256, 4, 128, seed=43)
    out = spargeattn(q, k, v, topk=0.8)
    report("return_lse=False -> single tensor", isinstance(out, torch.Tensor),
           f"type={type(out).__name__}")
    report("single-tensor shape", out.shape == (2, 256, 4, 128), f"shape={tuple(out.shape)}")
    out2, lse = spargeattn(q, k, v, topk=0.8, return_lse=True)
    report("return_lse=True -> tuple", isinstance(out2, torch.Tensor) and isinstance(lse, torch.Tensor))
    report("lse shape [B,H,Sq]", lse.shape == (2, 4, 256), f"shape={tuple(lse.shape)}")
    report("lse fp32", lse.dtype == torch.float32, str(lse.dtype))


def binding_gates():
    import sparge_attn_cuda
    print("== binding gates ==")
    q, k, v = make_nhd(1, 256, 4, 128, seed=42)
    from einops import rearrange
    from spargeattention.triton.meansim_fuse_quant_per_block import (
        get_block_map_meansim_fuse_quant,
    )
    sm = 1.0 / (128 ** 0.5)
    km = k.mean(dim=1, keepdim=True)
    mask, q_i8, q_sc, k_i8, k_sc = get_block_map_meansim_fuse_quant(
        rearrange(q, "... L H D -> ... H L D"), rearrange(k, "... L H D -> ... H L D"),
        km=km, BLKQ=128, BLKK=64, simthreshd1=-0.1, topk=0.8,
        return_lut=False, attention_sink=False, sm_scale=sm)
    qn = rearrange(q_i8, "... H L D -> ... L H D").contiguous()
    kn = rearrange(k_i8, "... H L D -> ... L H D").contiguous()
    pv = torch.tensor([25.0], device=DEV)

    # mask must be bool
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            qn, kn, v.contiguous(), q_sc, k_sc, False, mask.int(), pv)
        report("mask non-bool rejected", False, "no exception")
    except RuntimeError as e:
        report("mask non-bool rejected", "kBool" in str(e), str(e)[:70])

    # pvthreshd must be scalar (a [H] tensor is rejected by .item())
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            qn, kn, v.contiguous(), q_sc, k_sc, False, mask,
            torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEV))
        report("pvthreshd [H] tensor rejected", False, "no exception")
    except RuntimeError as e:
        report("pvthreshd [H] tensor rejected", "Scalar" in str(e), str(e)[:80])

    # GQA divisibility — public API: the quantizer's GQA path fails first with
    # a tensor-shape RuntimeError (same as the vendor reference: the Python
    # layer is kept line-for-line); the binding carries the explicit check.
    q2, k2, v2 = make_nhd(1, 128, 3, 128, sk=128, hkv=2, seed=44)
    try:
        from spargeattention import spargeattn
        spargeattn(q2, k2, v2, topk=0.8)
        report("GQA non-divisible rejected (public)", False, "no exception")
    except RuntimeError:
        report("GQA non-divisible rejected (public)", True, "RuntimeError from quantizer path")
    except Exception as e:
        report("GQA non-divisible rejected (public)", False, f"{type(e).__name__}: {e}")
    # binding-level explicit divisibility check
    q3 = torch.zeros(1, 128, 3, 128, dtype=torch.int8, device=DEV)
    k3 = torch.zeros(1, 128, 2, 128, dtype=torch.int8, device=DEV)
    v3 = torch.zeros(1, 128, 2, 128, dtype=torch.float16, device=DEV)
    try:
        sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(
            q3, k3, v3,
            torch.zeros(1, 3, 1, device=DEV), torch.zeros(1, 2, 2, device=DEV),
            False, torch.zeros(1, 3, 1, 2, dtype=torch.bool, device=DEV),
            torch.tensor([25.0], device=DEV))
        report("GQA non-divisible rejected (binding)", False, "no exception")
    except RuntimeError as e:
        report("GQA non-divisible rejected (binding)", "divisible" in str(e), str(e)[:70])


def hyperparameter_forms():
    from spargeattention import spargeattn
    print("== hyperparameter forms ==")
    q, k, v = make_nhd(1, 256, 4, 128, seed=42)
    # per-head topk tensor (reference crashed: missing Tensor import)
    tk = torch.tensor([0.5, 0.6, 0.7, 0.8], device=DEV)
    try:
        out = spargeattn(q, k, v, topk=tk)
        report("per-head topk tensor", isinstance(out, torch.Tensor), f"shape={tuple(out.shape)}")
    except Exception as e:
        report("per-head topk tensor", False, f"{type(e).__name__}: {e}")
    # per-head simthreshd1 tensor
    st = torch.full((4,), -0.2, device=DEV)
    try:
        out = spargeattn(q, k, v, simthreshd1=st)
        report("per-head simthreshd1 tensor", isinstance(out, torch.Tensor))
    except Exception as e:
        report("per-head simthreshd1 tensor", False, f"{type(e).__name__}: {e}")
    # 0-dim tensor hyperparameter
    try:
        out = spargeattn(q, k, v, topk=torch.tensor(0.7, device=DEV))
        report("0-dim topk tensor", isinstance(out, torch.Tensor))
    except Exception as e:
        report("0-dim topk tensor", False, f"{type(e).__name__}: {e}")


def numeric_paths():
    from spargeattention import spargeattn
    print("== numeric paths (smooth_k / sm_scale / sink) ==")
    q, k, v = make_nhd(1, 256, 4, 128, seed=42)
    # smooth_k=False runs and is deterministic
    o1 = spargeattn(q, k, v, smooth_k=False)
    o2 = spargeattn(q, k, v, smooth_k=False)
    report("smooth_k=False runs + deterministic", torch.equal(o1, o2))
    # custom sm_scale
    o3 = spargeattn(q, k, v, sm_scale=0.125)
    report("custom sm_scale runs", isinstance(o3, torch.Tensor) and bool(torch.isfinite(o3).all()))
    # attention_sink
    o4, l4 = spargeattn(q, k, v, attention_sink=True, return_lse=True)
    report("attention_sink runs", isinstance(o4, torch.Tensor) and bool(torch.isfinite(o4).all()))
    # causal
    o5 = spargeattn(q, k, v, is_causal=True)
    report("causal runs", isinstance(o5, torch.Tensor) and bool(torch.isfinite(o5).all()))
    # quantization_backend parameter accepted by the core API (always the
    # Triton fused path, same as the vendor reference module face; the
    # top-level spargeattn absorbs it via **kwargs without forwarding)
    from spargeattention.triton.core import spargeattn_qk_int8_pv_fp16
    o6 = spargeattn_qk_int8_pv_fp16(q, k, v, quantization_backend="cuda")
    o7 = spargeattn(q, k, v)
    report("quantization_backend accepted (triton path)",
           isinstance(o6, torch.Tensor) and torch.equal(o6, o7))


def main():
    print(f"spargeattention-Mars API-contract verification (torch {torch.__version__})")
    surface()
    layout_gates()
    head_dim_contract()
    return_lse_contract()
    binding_gates()
    hyperparameter_forms()
    numeric_paths()
    print(f"\nTOTAL: PASS={PASS} FAIL={FAIL}")
    if FAILURES:
        print("FAILED:", FAILURES)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()