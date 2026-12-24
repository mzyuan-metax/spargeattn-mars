"""Deviation attribution for the vendor-oracle grid (verification tool).

Loads one vendor + one ported oracle dump and attributes the vendor-vs-port
deviation:

  ref_correct  = full block mask AND bottom-right elementwise causal
                 (the port's semantics — correct sparse attention)
  ref_vendor   = the reference kernel's empirically pinned behavior:
                   non-causal: mask AND (k_blk <= nk-2)   [last K block dropped]
                   causal:     j < 128*(i//128)           [Q-block-first-row bound]
                 (both established by LSE tomography + confirmation runs on the
                 reference wheel; see AGENTS.md §5)

Verdict PASS when |vendor - ref_vendor| and |port - ref_correct| are both at
fp16 noise level — i.e. the entire vendor-vs-port deviation is attributable to
the reference's last-block-drop / causal-bound behavior, and each side matches
its own semantics.

Run under the port venv (needs the package's Triton quantizer):
  PYTHONPATH=<hpcc-torch-venv>/lib/python3.12/site-packages HPCC_PATH=/opt/hpcc \
  CUDA_VISIBLE_DEVICES=0 python oracle_attrib.py --vendor v.pt --mine m.pt
"""
import argparse

import torch

torch.backends.cuda.matmul.allow_tf32 = False
DEV = "cuda:0"


def refs(q, k, v, topk, is_causal):
    from spargeattention.triton.meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant
    from einops import rearrange

    B, Sq, H, D = q.shape
    Sk = k.shape[1]   # NHD: [B, Sk, Hkv, D]
    Hkv = k.shape[2]
    sm = 1.0 / (D ** 0.5)
    qh = rearrange(q, '... L H D -> ... H L D')
    kh = rearrange(k, '... L H D -> ... H L D')
    vh = rearrange(v.float(), '... L H D -> ... H L D')
    km = k.mean(dim=1, keepdim=True)
    if q.dtype == torch.bfloat16:
        vh = rearrange(v.to(torch.float16).float(), '... L H D -> ... H L D')
    mask, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(
        qh, kh, km=km, BLKQ=128, BLKK=64, simthreshd1=-0.1, topk=topk,
        return_lut=False, attention_sink=False, sm_scale=sm)
    nq, nk = mask.shape[2], mask.shape[3]
    qi = (torch.arange(Sq, device=DEV) // 128).clamp(max=nq - 1)
    ki = (torch.arange(Sk, device=DEV) // 64).clamp(max=nk - 1)
    k_int8_e, k_scale_e = k_int8.float(), k_scale
    if H > Hkv:
        k_int8_e = k_int8_e.repeat_interleave(H // Hkv, dim=1)
        k_scale_e = k_scale_e.repeat_interleave(H // Hkv, dim=1)
    s_int = torch.matmul(q_int8.float(), rearrange(k_int8_e, '... H L D -> ... H D L'))
    s = s_int * q_scale[:, :, qi].unsqueeze(-1) * k_scale_e[:, :, ki].unsqueeze(-2)

    me = mask.repeat_interleave(128, dim=2).repeat_interleave(64, dim=3)[:, :, :Sq, :Sk]
    i = torch.arange(Sq, device=DEV).unsqueeze(-1)
    j = torch.arange(Sk, device=DEV).unsqueeze(0)

    if is_causal:
        m_correct = me & (j <= Sk - Sq + i)
        # Pinned reference-causal rule (Sq==Sk grids, empirically confirmed):
        #   - a Q CTA is processed only when (m_block+1)*128 <= Sq — partial
        #     last CTAs (Sq % 128 != 0) come out entirely empty (O=0, LSE=+inf);
        #   - processed Q block q attends to mask AND (j < 128*q) (the block
        #     mask IS respected within the causal band; the diagonal band is
        #     dropped — first-row bound).
        full_cta_rows = i < (Sq // 128) * 128
        m_vendor = me & (j < 128 * (i // 128)).expand_as(me) & full_cta_rows
    else:
        m_correct = me
        kv = (torch.arange(Sk, device=DEV) // 64)
        qb = (torch.arange(Sq, device=DEV) // 128)
        m_vendor = me & (kv.unsqueeze(0) <= (nk - 2)).unsqueeze(0)  # last K block dropped

    def attn(m):
        sm_ = s.masked_fill(~m, -float("inf"))
        empty = ~m.any(dim=-1, keepdim=True)
        p = torch.softmax(sm_, dim=-1)
        p = torch.where(empty, torch.zeros_like(p), p)
        vhe = vh
        if H > Hkv:
            vhe = vh.repeat_interleave(H // Hkv, dim=1)
        o = torch.matmul(p, vhe)
        o = rearrange(o, '... H L D -> ... L H D')  # dumps store NHD out
        lse = torch.logsumexp(sm_, dim=-1)
        lse = torch.where(empty.squeeze(-1), torch.full_like(lse, float("inf")), lse)
        return o, lse

    return attn(m_correct), attn(m_vendor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--mine", required=True)
    args = ap.parse_args()

    a = torch.load(args.vendor)
    b = torch.load(args.mine)
    for t in ("q", "k", "v"):
        assert torch.equal(a[t], b[t]), f"input mismatch on {t}"
    q, k, v = a["q"].to(DEV), a["k"].to(DEV), a["v"].to(DEV)
    topk = a["args"]["topk"]
    is_causal = bool(a["args"]["causal"])

    (oc, lc), (ov, lv) = refs(q, k, v, topk, is_causal)
    vo, vl = a["out"].to(DEV), a["lse"].to(DEV)
    mo, ml = b["out"].to(DEV), b["lse"].to(DEV)

    def mx(x, y):
        d = (x.float() - y.float()).abs()
        d = d[torch.isfinite(d)]
        return d.max().item() if d.numel() else 0.0

    print(f"vendor-vs-vendorref  out={mx(vo, ov):.6f} lse={mx(vl, lv):.6f}")
    print(f"mine  -vs-correctref out={mx(mo, oc):.6f} lse={mx(ml, lc):.6f}")
    print(f"mine  -vs-vendor     out={mx(mo, vo):.6f} lse={mx(ml, vl):.6f}")
    print(f"correctref-vs-vendorref out={mx(oc, ov):.6f} lse={mx(lc, lv):.6f}")
    ok = mx(vo, ov) <= 5e-3 and mx(mo, oc) <= 5e-3
    print(f"ATTRIB: {'PASS' if ok else 'FAIL'} (each side matches its own semantics at fp16 noise)")


if __name__ == "__main__":
    main()