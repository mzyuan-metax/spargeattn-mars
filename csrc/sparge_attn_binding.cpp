/******************************************************************************
 * Copyright (c) 2025 by SpargeAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SpargeAttention-Mars: host-side entry points + pybind for the
 * sparge_attn_cuda extension. Quantization + block-map production happen
 * Python-side (the fused mean-pool / cosine-sim / top-cdf Triton quantizer);
 * the kernel here consumes pre-quantized Q/K with their block scales, the
 * block-sparse mask, and a scalar PV-skip threshold.
 ******************************************************************************/

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <tuple>

#include "sparge_attn_cuda.h"

namespace sparge_attn {

#define SPARGE_CHECK_CUDA(cond, msg) do if (!(cond)) { throw std::runtime_error(msg); } while (0)

std::tuple<torch::Tensor, torch::Tensor> qk_int8_sv_f16_accum_f32_attn(
    torch::Tensor query, torch::Tensor key, torch::Tensor value,
    torch::Tensor query_scale, torch::Tensor key_scale, bool is_causal,
    torch::Tensor mask, torch::Tensor pvthreshd) {

    SPARGE_CHECK_CUDA(query.is_cuda() && key.is_cuda() && value.is_cuda(),
                      "Q/K/V must be CUDA tensors");
    SPARGE_CHECK_CUDA(query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
                      "Q/K/V must be rank-4 NHD tensors");
    // Reference behavior: the kernel supports head_dim=128 only (the Python
    // side pads 64 < head_dim < 128 up to 128; smaller heads reach here at 64
    // and are rejected with this message).
    SPARGE_CHECK_CUDA(query.size(3) == 128 && key.size(3) == 128 && value.size(3) == 128,
                      "headdim must be 128 for spargeattention!");
    SPARGE_CHECK_CUDA(query.size(0) == key.size(0) && key.size(0) == value.size(0),
                      "Q/K/V batch mismatch");
    SPARGE_CHECK_CUDA(key.size(1) == value.size(1), "K/V seqlen mismatch");
    SPARGE_CHECK_CUDA(query.size(2) % key.size(2) == 0 && query.size(2) >= key.size(2),
                      "num_qo_heads must be divisible by num_kv_heads");
    SPARGE_CHECK_CUDA(query.size(1) >= 1 && key.size(1) >= 1, "seqlen must be >= 1");
    // The Python layer hands over q/k rearranged from the quantizer's HND
    // layout, i.e. strided (permuted) NHD views; the kernel addresses them
    // through the explicit batch/row/head strides, so only the last dim is
    // required to be contiguous (same contract as the Python-side assert).
    SPARGE_CHECK_CUDA(query.stride(3) == 1 && key.stride(3) == 1 && value.stride(3) == 1,
                      "last dim of Q/K/V must be contiguous");
    SPARGE_CHECK_CUDA(query.scalar_type() == at::kChar && key.scalar_type() == at::kChar,
                      "Q/K must be int8 (pre-quantized)");
    SPARGE_CHECK_CUDA(value.scalar_type() == at::kHalf,
                      "V must be fp16 for the INT8-QK + FP16-PV path");

    const int batch = query.size(0), seqlen_q = query.size(1), h_q = query.size(2);
    const int seqlen_k = key.size(1), h_kv = key.size(2);
    const int q_blocks = (seqlen_q + 127) / 128;   // BLKQ=128
    const int k_blocks = (seqlen_k + 63) / 64;     // BLKK=64

    SPARGE_CHECK_CUDA(query_scale.scalar_type() == at::kFloat && key_scale.scalar_type() == at::kFloat,
                      "Q/K scales must be fp32");
    SPARGE_CHECK_CUDA(query_scale.dim() == 3 && query_scale.size(0) == batch && query_scale.size(1) == h_q
                      && query_scale.size(2) == q_blocks && query_scale.is_contiguous(),
                      "unexpected Q scale shape");
    SPARGE_CHECK_CUDA(key_scale.dim() == 3 && key_scale.size(0) == batch && key_scale.size(1) == h_kv
                      && key_scale.size(2) == k_blocks && key_scale.is_contiguous(),
                      "unexpected K scale shape");

    TORCH_CHECK(mask.scalar_type() == at::kBool, "mask_dtype == torch::kBool");
    SPARGE_CHECK_CUDA(mask.dim() == 4 && mask.size(0) == batch && mask.size(1) == h_q
                      && mask.size(2) == q_blocks && mask.size(3) == k_blocks && mask.is_contiguous(),
                      "unexpected block mask shape");

    // Reference behavior: the threshold is consumed as a scalar.
    const float pv_threshold = pvthreshd.item<float>();

    auto out = torch::empty({batch, seqlen_q, h_q, 128},
                            query.options().dtype(at::kHalf));
    auto lse = torch::empty({batch, h_q, seqlen_q},
                            query.options().dtype(at::kFloat));

    SpargeFwdParams p{};
    p.q_ptr = query.data_ptr();
    p.k_ptr = key.data_ptr();
    p.v_ptr = value.data_ptr();
    p.o_ptr = out.data_ptr();
    p.lse_ptr = reinterpret_cast<float*>(lse.data_ptr());
    p.q_scale_ptr = reinterpret_cast<const float*>(query_scale.data_ptr());
    p.k_scale_ptr = reinterpret_cast<const float*>(key_scale.data_ptr());
    p.mask_ptr = reinterpret_cast<const bool*>(mask.data_ptr());
    p.batch = batch;
    p.seqlen_q = seqlen_q;
    p.seqlen_k = seqlen_k;
    p.h_q = h_q;
    p.h_kv = h_kv;
    p.head_dim = 128;
    p.q_scale_blocks = q_blocks;
    p.k_scale_blocks = k_blocks;
    p.pv_threshold = pv_threshold;
    p.q_batch_stride = query.stride(0); p.q_row_stride = query.stride(1); p.q_head_stride = query.stride(2);
    p.k_batch_stride = key.stride(0);   p.k_row_stride = key.stride(1);   p.k_head_stride = key.stride(2);
    p.v_batch_stride = value.stride(0); p.v_row_stride = value.stride(1); p.v_head_stride = value.stride(2);
    p.o_batch_stride = out.stride(0);   p.o_row_stride = out.stride(1);   p.o_head_stride = out.stride(2);
    p.lse_batch_stride = lse.stride(0); p.lse_head_stride = lse.stride(1);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    run_sparge_fwd_int8_fp16(p, stream, is_causal);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

} // namespace sparge_attn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qk_int8_sv_f16_accum_f32_attn", &sparge_attn::qk_int8_sv_f16_accum_f32_attn,
          "SpargeAttention INT8-QK + FP16-PV block-sparse forward (Mars HTHPCC)");
}