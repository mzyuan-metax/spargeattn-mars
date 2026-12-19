import torch
import sparge_attn_cuda
from typing import Any, List, Literal, Optional, Tuple, Union
from einops import rearrange

from .meansim_fuse_quant_per_block import get_block_map_meansim_fuse_quant

@torch.compiler.disable
def spargeattn_qk_int8_pv_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk: float = 0.8,
    simthreshd1: float = -0.1,
    pvthreshd: float = 25,
    attention_sink: bool = False,
    tensor_layout: str = "NHD",
    quantization_backend: str = "triton",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SpargeAttention with per-block INT8 quantization for Q and K, FP16 PV with FP32 accumulation.
    The block-sparse mask is produced by the fused mean-pool / cosine-similarity / top-cdf
    quantizer; the native kernel consumes the quantized Q/K plus the block mask.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    topk : float
        Top Cdf parameter, (0, 1).
        example: topk = 0.8, for top 80% numbers in each row of qkT, mask = 1.
        Default: 0.8.

    simthreshd1 : float
        When CosSim(X) < simthreshd1, we set the block mask = 1 , indicating the specific block has low similarity and should not be skipped.
        Default: -0.1.

    pvthreshd : float

    attention_sink : bool

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    quantization_backend : str
        The quantization backend, either "triton" or "cuda".
        "cuda" backend offers better performance due to kernel fusion.

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16``, ``torch.bfloat16`` or ``torch.float32``.
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    # only support NHD
    assert tensor_layout == "NHD"

    torch.cuda.set_device(v.device)

    head_dim_og = q.size(-1)

    if head_dim_og < 64:
        q = torch.nn.functional.pad(q, (0, 64 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 64 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 64 - head_dim_og))
    elif head_dim_og > 64 and head_dim_og < 128:
        q = torch.nn.functional.pad(q, (0, 128 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 128 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 128 - head_dim_og))
    elif head_dim_og > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim_og}")

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    seq_dim = 1 if tensor_layout == "NHD" else 2

    if smooth_k:
        km = k.mean(dim=seq_dim, keepdim=True)
        if return_lse:
            # GQA-safe: expand the per-KV-head mean to the Q heads before the
            # contraction (the reference raised here when num_qo_heads !=
            # num_kv_heads). The value is informational only.
            h_ratio = q.size(2) // k.size(2) if tensor_layout == "NHD" else q.size(1) // k.size(1)
            if tensor_layout == "NHD":
                km_q = km.repeat_interleave(h_ratio, dim=2)
                lse_correction = torch.matmul(q.transpose(1, 2), km_q.transpose(1, 2).transpose(2, 3)).squeeze(-1).to(torch.float32)
            else:
                km_q = km.repeat_interleave(h_ratio, dim=1)
                lse_correction = torch.matmul(q, km_q.transpose(2, 3)).squeeze(-1).to(torch.float32)
    else:
        km = None

    if dtype == torch.bfloat16:
        v = v.to(torch.float16)

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    # Since we're doing mean pooling and self cosine similarity on dimension N and D, we rearrange q, k, v to HND layout.
    if tensor_layout == 'NHD':
        q, k, v = map(lambda t: rearrange(t, '... L H D -> ... H L D'), (q, k, v))

    # only support per block
    sparge_mask, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(q, k, km=km, BLKQ=128, BLKK=64, simthreshd1=simthreshd1, topk=topk, return_lut=False, attention_sink=attention_sink, sm_scale=sm_scale)

    if tensor_layout == 'NHD':
        q_int8, k_int8, v = map(lambda t: rearrange(t, '... H L D -> ... L H D'), (q_int8, k_int8, v))

    pvthreshd = torch.tensor([pvthreshd], dtype=torch.float32, device='cuda')
    out, lse = sparge_attn_cuda.qk_int8_sv_f16_accum_f32_attn(q_int8, k_int8, v, q_scale, k_scale, is_causal, sparge_mask, pvthreshd)

    # Restore the caller's head_dim (the kernel operates on the padded width).
    out = out[..., :head_dim_og]

    if return_lse:
        return out, lse
    return out