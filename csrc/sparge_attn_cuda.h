/******************************************************************************
 * Copyright (c) 2025 by SpargeAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SpargeAttention-Mars: block-sparse quantized attention forward entry points
 * (sparge_attn_cuda).
 ******************************************************************************/

#pragma once

#include <torch/extension.h>
#include <tuple>

namespace sparge_attn {

// Forward params for the block-sparse quantized attention kernel. All Q/K/V/O
// tensors are NHD ([batch, seqlen, heads, head_dim], head_dim=128, contiguous).
// Q/K arrive already quantized (int8) with per-block fp32 scales; the sm_scale
// is baked into Q by the Python-side quantizer, so the kernel applies only the
// block scales. The block-sparse mask is [B, Hq, ceil(Sq/128), ceil(Sk/64)]
// bool: mask[b,h,qb,nb]=1 means the 128x64 block is computed.
struct SpargeFwdParams {
    const void* q_ptr;        // [B, Sq, Hq, D]   int8
    const void* k_ptr;        // [B, Sk, Hkv, D]  int8
    const void* v_ptr;        // [B, Sk, Hkv, D]  fp16
    void* o_ptr;              // [B, Sq, Hq, D]   fp16
    float* lse_ptr;           // [B, Hq, Sq]      natural-log LSE
    const float* q_scale_ptr; // [B, Hq, ceil(Sq/128)]
    const float* k_scale_ptr; // [B, Hkv, ceil(Sk/64)]
    const bool* mask_ptr;     // [B, Hq, ceil(Sq/128), ceil(Sk/64)]

    int batch;
    int seqlen_q;
    int seqlen_k;
    int h_q;
    int h_kv;
    int head_dim;
    int q_scale_blocks;  // ceil(Sq / 128) — Q scale / mask Q-block count
    int k_scale_blocks;  // ceil(Sk / 64)  — K scale / mask K-block count
    float pv_threshold;  // scalar PV-skip threshold (P-block contribution gate)

    int64_t q_batch_stride, q_row_stride, q_head_stride;
    int64_t k_batch_stride, k_row_stride, k_head_stride;
    int64_t v_batch_stride, v_row_stride, v_head_stride;
    int64_t o_batch_stride, o_row_stride, o_head_stride;
    int64_t lse_batch_stride, lse_head_stride;
};

// INT8-QK + FP16-PV with FP32 accumulation and block-sparse skipping.
// Returns (out fp16 [B,Sq,Hq,D], lse fp32 [B,Hq,Sq]).
std::tuple<torch::Tensor, torch::Tensor> qk_int8_sv_f16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal,
    torch::Tensor mask, torch::Tensor pvthreshd);

// Kernel launch entry point (defined in the csrc/inst instantiation TU).
void run_sparge_fwd_int8_fp16(const SpargeFwdParams& params, cudaStream_t stream, bool is_causal);

} // namespace sparge_attn