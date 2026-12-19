/******************************************************************************
 * Copyright (c) 2025 by SpargeAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SpargeAttention-Mars block-sparse quantized attention forward kernel
 * (head_dim=128, NHD layout, INT8-QK + FP16-PV with FP32 accumulation).
 *
 * Structure: FlashAttention-2-style tiled forward (one CTA per [kBlockM, Hq, B]
 * tile, online softmax in FP32 with exp2), adapted to the Mars HTHPCC execution
 * model (64-lane warps, SDK 16x16x16 MMA atoms, 64KB smem per block), plus the
 * SpargeAttn block-sparse machinery:
 *
 *  - Block-sparse skipping: the Python-side fused quantizer produces a
 *    [B, Hq, ceil(Sq/128), ceil(Sk/64)] bool mask (mean-pool + cosine-sim +
 *    top-cdf selection). A CTA (64 Q rows) reads mask[b, h, q_row/128, n] per
 *    K block and skips the whole 128x64 block when the mask is 0 (the block
 *    then contributes to neither numerator nor denominator).
 *  - QK^T runs on the FP16 MMA atom over exactly-dequantized int8 sources, so
 *    the contraction is the bit-exact integer result (FP32 accumulation).
 *  - Per-block scales: Q rows consume q_scale[b, h, row/128] (one scale per
 *    128-row group — the Python quantizer produces exactly this granularity,
 *    BLKQ=128); K columns consume k_scale[b, kv_head, col/64] (BLKK=64).
 *    sm_scale is baked into Q by the Python quantizer.
 *  - PV-skip (pvthreshd): a kept K block is still skipped when, for every Q
 *    row of the CTA, (block row max - running row max) <= -pvthreshd — i.e.
 *    all of the block's softmax weights would be <= exp(-pvthreshd) of the
 *    running maximum (the contribution is negligible). The decision is
 *    CTA-uniform (reduced across warps through smem), matching the upstream
 *    per-block threshold mode. Skipped blocks leave m/l/O untouched.
 *  - Causal masking is bottom-right aligned (col j allowed iff j <= Sk - Sq +
 *    i) and applied elementwise within every kept block.
 *  - Rows without any valid column report O=0 and LSE=+inf (reference
 *    convention for this kernel family).
 *  - The returned LSE is the natural-log LSE of the (K-smoothed) kept logits;
 *    no smoothing correction is applied (reference behavior).
 ******************************************************************************/

#pragma once

#include <cstdint>
#include <algorithm>

#include "cute/tensor.hpp"

#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "sparge_attn_cuda.h"
#include "sparge_kernel_traits.h"
#include "sparge_utils.h"

namespace sparge_attn {

using namespace cute;

constexpr float kMLog2E = 1.4426950408889634f;
constexpr float kLn2    = 0.6931471805599453f;

template<bool Is_causal, typename KernelTraits>
__global__ void sparge_qk_fwd_kernel(const SpargeFwdParams params) {
    constexpr int kBlockM = KernelTraits::kBlockM;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;
    constexpr int kNWarps = KernelTraits::kNWarps;
    using ElementQKIn = typename KernelTraits::ElementQKIn;
    using ElementQKCompute = typename KernelTraits::ElementQKCompute;
    using ElementVIn = typename KernelTraits::ElementVIn;
    using ElementVUse = typename KernelTraits::ElementVUse;
    using ElementOut = typename KernelTraits::ElementOut;

    extern __shared__ char smem_raw[];
    ElementQKCompute* sQ = reinterpret_cast<ElementQKCompute*>(smem_raw);
    ElementQKCompute* sK = sQ + kBlockM * kHeadDim;
    ElementVUse* sV = reinterpret_cast<ElementVUse*>(sK + kBlockN * kHeadDim);
    // Cross-warp reduction buffer for the CTA-uniform PV-skip decision.
    float* smem_red = reinterpret_cast<float*>(sV + kBlockN * kHeadDim);

    const int tidx = threadIdx.x;
    const int bidb = blockIdx.z;
    const int bidh = blockIdx.y;
    const int m_block = blockIdx.x;

    const int h_kv_ratio = params.h_q / params.h_kv;
    const int kv_head = bidh / h_kv_ratio;

    const int q_row_base = m_block * kBlockM;
    const int q_rows_valid = min(kBlockM, params.seqlen_q - q_row_base);
    // Mask / Q-scale index: one entry per 128 Q rows (BLKQ=128). Every row of
    // this CTA shares the group index (kBlockM=64 divides 128).
    const int q_block = q_row_base / 128;

    // ---- Q tile: gmem (int8) -> dequant -> smem (fp16), row-predicated ----
    {
        const ElementQKIn* q_src = reinterpret_cast<const ElementQKIn*>(params.q_ptr)
            + bidb * params.q_batch_stride + bidh * params.q_head_stride
            + q_row_base * params.q_row_stride;
        for (int idx = tidx; idx < kBlockM * kHeadDim; idx += blockDim.x) {
            const int r = idx / kHeadDim;
            const int c = idx % kHeadDim;
            sQ[idx] = (r < q_rows_valid)
                ? dequant_to_half<ElementQKIn>(q_src[r * params.q_row_stride + c])
                : ElementQKCompute(0);
        }
    }

    // Q block scale: row i consumes q_scale[b, h, i / 128].
    const float q_scale_val = params.q_scale_ptr[(bidb * params.h_q + bidh) * params.q_scale_blocks + q_block];

    // ---- MMA setup ----
    typename KernelTraits::TiledMmaQK tiled_mma_qk;
    typename KernelTraits::TiledMmaPV tiled_mma_pv;
    auto thr_mma_qk = tiled_mma_qk.get_thread_slice(tidx);
    auto thr_mma_pv = tiled_mma_pv.get_thread_slice(tidx);

    Tensor sQt = make_tensor(make_smem_ptr(sQ), typename KernelTraits::SmemLayoutQK{});
    Tensor sKt = make_tensor(make_smem_ptr(sK), typename KernelTraits::SmemLayoutKV{});
    Tensor sVt = make_tensor(make_smem_ptr(sV), typename KernelTraits::SmemLayoutVTransposed{});

    auto tSrQ = thr_mma_qk.partition_fragment_A(sQt);   // (MMA, MMA_M, MMA_K)
    auto tSrK = thr_mma_qk.partition_fragment_B(sKt);   // (MMA, MMA_N, MMA_K)
    auto tOrVt = thr_mma_pv.partition_fragment_B(sVt);  // (MMA, MMA_N=D/16, MMA_K=kBlockN/16)

    auto smem_tiled_copy_Q = make_tiled_copy_A(typename KernelTraits::SmemCopyAtomQK{}, tiled_mma_qk);
    auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
    auto tSsQ = smem_thr_copy_Q.partition_S(sQt);
    auto smem_tiled_copy_K = make_tiled_copy_B(typename KernelTraits::SmemCopyAtomQK{}, tiled_mma_qk);
    auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
    auto tSsK = smem_thr_copy_K.partition_S(sKt);
    auto smem_tiled_copy_V = make_tiled_copy_B(typename KernelTraits::SmemCopyAtomV{}, tiled_mma_pv);
    auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
    auto tOsVt = smem_thr_copy_V.partition_S(sVt);

    auto acc_o = partition_fragment_C(tiled_mma_pv, Shape<Int<kBlockM>, Int<kHeadDim>>{});
    clear(acc_o);

    // Row statistics (fp32). All lanes sharing a row hold identical values after
    // the Partialreduce64 updates below.
    Tensor m_i = make_tensor<float>(make_shape(size<1>(acc_o)));
    Tensor l_i = make_tensor<float>(make_shape(size<1>(acc_o)));
    #pragma unroll
    for (int mi = 0; mi < size<1>(acc_o); ++mi) { m_i(mi) = -INFINITY; l_i(mi) = 0.0f; }

    // Identity layouts for coordinate-driven masking / epilogue stores.
    auto cS = make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
    auto tScS = thr_mma_qk.partition_C(cS);
    auto cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
    auto tOcO = thr_mma_pv.partition_C(cO);

    // Block-mask row base: mask[b, h, q_block, :] has k_scale_blocks entries.
    const bool* mask_row = params.mask_ptr
        + ((int64_t)(bidb * params.h_q + bidh) * params.q_scale_blocks + q_block) * params.k_scale_blocks;

    int n_block_max = cute::ceil_div(params.seqlen_k, kBlockN);
    if constexpr (Is_causal) {
        // Bottom-right alignment: row i attends to col j <= Sk - Sq + i.
        n_block_max = std::min(n_block_max,
            cute::ceil_div(params.seqlen_k - params.seqlen_q + (m_block + 1) * kBlockM, kBlockN));
    }

    const int warp_id = tidx / 64;   // htcore warp = 64 lanes
    MaxOp<float> max_op;
    SumOp<float> sum_op;

    for (int n_block = 0; n_block < n_block_max; ++n_block) {
        // ---- Block-sparse skip: mask=0 drops the whole 128x64 block ----
        if (!mask_row[n_block]) { continue; }

        const int n_row_base = n_block * kBlockN;
        const int n_rows_valid = min(kBlockN, params.seqlen_k - n_row_base);

        // ---- K tile (dequant -> fp16 smem) + V tile (convert -> smem) ----
        {
            const ElementQKIn* k_src = reinterpret_cast<const ElementQKIn*>(params.k_ptr)
                + bidb * params.k_batch_stride + kv_head * params.k_head_stride
                + n_row_base * params.k_row_stride;
            const ElementVIn* v_src = reinterpret_cast<const ElementVIn*>(params.v_ptr)
                + bidb * params.v_batch_stride + kv_head * params.v_head_stride
                + n_row_base * params.v_row_stride;
            for (int idx = tidx; idx < kBlockN * kHeadDim; idx += blockDim.x) {
                const int r = idx / kHeadDim;
                const int c = idx % kHeadDim;
                if (r < n_rows_valid) {
                    sK[idx] = dequant_to_half<ElementQKIn>(k_src[r * params.k_row_stride + c]);
                    sV[idx] = v_src[r * params.v_row_stride + c];
                } else {
                    sK[idx] = ElementQKCompute(0);
                    sV[idx] = ElementVUse(0);
                }
            }
        }
        __syncthreads();

        // ---- QK^T (exact integer contraction via FP16 MMA + FP32 accum) ----
        auto acc_s = partition_fragment_C(tiled_mma_qk, Shape<Int<kBlockM>, Int<kBlockN>>{});
        clear(acc_s);
        gemm(acc_s, tSrQ, tSrK, tSsQ, tSsK, tiled_mma_qk,
             smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K);

        // ---- Dequantize: S *= q_scale[group] * k_scale[col block] ----
        const float k_scale_val = params.k_scale_ptr[(bidb * params.h_kv + kv_head) * params.k_scale_blocks + n_block];
        const float dq_scale = q_scale_val * k_scale_val;
        #pragma unroll
        for (int v = 0; v < size<0>(acc_s); ++v) {
            #pragma unroll
            for (int mi = 0; mi < size<1>(acc_s); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    acc_s(v, mi, ni) *= dq_scale;
                }
            }
        }

        // ---- Masking: K tail (j >= Sk) and causal (j > Sk - Sq + i) ----
        #pragma unroll
        for (int v = 0; v < size<0>(acc_s); ++v) {
            #pragma unroll
            for (int mi = 0; mi < size<1>(acc_s); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    const auto coord = tScS(v, mi, ni);
                    const int i_g = q_row_base + get<0>(coord);
                    const int j_g = n_row_base + get<1>(coord);
                    bool masked = (j_g >= params.seqlen_k);
                    if constexpr (Is_causal) {
                        masked = masked || (j_g > params.seqlen_k - params.seqlen_q + i_g);
                    }
                    if (masked) { acc_s(v, mi, ni) = -INFINITY; }
                }
            }
        }

        // ---- PV-skip decision (CTA-uniform) ----
        // Per-row block max over this K block, then per-row diff vs the running
        // max. Fully-masked rows contribute -inf (never force a compute); rows
        // meeting a not-yet-seen maximum contribute +inf (always compute).
        float warp_max_diff = -INFINITY;
        #pragma unroll
        for (int mi = 0; mi < size<1>(acc_o); ++mi) {
            float m_cur = -INFINITY;
            #pragma unroll
            for (int v = 0; v < size<0>(acc_s); ++v) {
                #pragma unroll
                for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                    m_cur = max_op(m_cur, acc_s(v, mi, ni));
                }
            }
            m_cur = Partialreduce64::run(m_cur, max_op);   // row max; 4 row-lanes agree
            const float m_old = m_i(mi);
            float row_diff;
            if (m_cur == -INFINITY) { row_diff = -INFINITY; }
            else if (m_old == -INFINITY) {
                // First block meeting this row: finite sentinel (upstream uses a
                // -5e6-initialized running max, i.e. diff ~ +5e6) so an extreme
                // negative pvthreshd (e.g. -1e30) skips even the first block —
                // matching the reference's all-skip behavior (O=0, LSE=+inf).
                row_diff = 5000000.0f;
            } else { row_diff = m_cur - m_old; }
            warp_max_diff = max_op(warp_max_diff, row_diff);
        }
        // Full 64-lane warp reduction, then cross-warp via smem.
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
            warp_max_diff = max_op(warp_max_diff, __shfl_xor_sync(uint64_t(-1), warp_max_diff, off));
        }
        if ((tidx & 63) == 0) { smem_red[warp_id] = warp_max_diff; }
        __syncthreads();
        float cta_max_diff = -INFINITY;
        #pragma unroll
        for (int w = 0; w < kNWarps; ++w) { cta_max_diff = max_op(cta_max_diff, smem_red[w]); }
        // Compute unless every row's block max is more than pvthreshd below its
        // running max (NaN-safe: comparisons on -inf/+inf are exact here).
        const bool do_pv = (cta_max_diff + params.pv_threshold > 0.0f);

        if (do_pv) {
            // ---- Online softmax update (FA2 pattern, exp2 space) ----
            #pragma unroll
            for (int mi = 0; mi < size<1>(acc_o); ++mi) {
                float m_cur = -INFINITY;
                #pragma unroll
                for (int v = 0; v < size<0>(acc_s); ++v) {
                    #pragma unroll
                    for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                        m_cur = max_op(m_cur, acc_s(v, mi, ni));
                    }
                }
                m_cur = Partialreduce64::run(m_cur, max_op);

                const float m_old = m_i(mi);
                const float m_new = max_op(m_old, m_cur);
                const float scale_old = (m_old == -INFINITY) ? 0.0f : exp2f((m_old - m_new) * kMLog2E);

                // Rescale the running output accumulator.
                #pragma unroll
                for (int v = 0; v < size<0>(acc_o); ++v) {
                    #pragma unroll
                    for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                        acc_o(v, mi, ni) *= scale_old;
                    }
                }

                // P = exp2((S - m_new) * log2e); the two-term form keeps (-inf) cases NaN-free.
                const float m_scaled = (m_new == -INFINITY) ? 0.0f : m_new * kMLog2E;
                float l_cur = 0.0f;
                #pragma unroll
                for (int v = 0; v < size<0>(acc_s); ++v) {
                    #pragma unroll
                    for (int ni = 0; ni < size<2>(acc_s); ++ni) {
                        const float p = exp2f(acc_s(v, mi, ni) * kMLog2E - m_scaled);
                        acc_s(v, mi, ni) = p;
                        l_cur += p;
                    }
                }
                l_cur = Partialreduce64::run(l_cur, sum_op);
                l_i(mi) = l_i(mi) * scale_old + l_cur;
                m_i(mi) = m_new;
            }

            // ---- PV: P (regs, FP16) @ V^T (smem) -> acc_o (FP32 accum) ----
            auto rP = convert_type<ElementVUse>(acc_s);
            auto tOrP = make_tensor(rP.data(),
                convert_layout_acc_Aregs<typename KernelTraits::TiledMmaPV>(rP.layout()));
            gemm_rs(acc_o, tOrP, tOrVt, tOsVt, tiled_mma_pv, smem_tiled_copy_V, smem_thr_copy_V);
        }
        __syncthreads();
    }

    // ---- Epilogue: normalize, store O and LSE ----
    ElementOut* o_base = reinterpret_cast<ElementOut*>(params.o_ptr)
        + bidb * params.o_batch_stride + bidh * params.o_head_stride;
    float* lse_base = params.lse_ptr + bidb * params.lse_batch_stride + bidh * params.lse_head_stride;

    #pragma unroll
    for (int mi = 0; mi < size<1>(acc_o); ++mi) {
        const float l = l_i(mi);
        const bool has_rows = (l > 0.0f);
        const float o_scale = has_rows ? (1.0f / l) : 0.0f;
        #pragma unroll
        for (int v = 0; v < size<0>(acc_o); ++v) {
            #pragma unroll
            for (int ni = 0; ni < size<2>(acc_o); ++ni) {
                acc_o(v, mi, ni) *= o_scale;
            }
        }
        // Natural-log LSE of the (smoothed) kept logits. Rows without any valid
        // column (no kept block / fully masked / PV-skipped everywhere) report
        // O=0 and LSE=+inf (reference convention for this kernel family).
        const float lse_val = has_rows ? (m_i(mi) + log2f(l) * kLn2) : INFINITY;
        const int row_g = q_row_base + get<0>(tOcO(_0{}, mi, _0{}));
        if (row_g < params.seqlen_q) { lse_base[row_g] = lse_val; }
    }

    auto rO = convert_type<ElementOut>(acc_o);
    #pragma unroll
    for (int v = 0; v < size<0>(rO); ++v) {
        #pragma unroll
        for (int mi = 0; mi < size<1>(rO); ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<2>(rO); ++ni) {
                const auto coord = tOcO(v, mi, ni);
                const int row_g = q_row_base + get<0>(coord);
                const int d = get<1>(coord);
                if (row_g < params.seqlen_q) {
                    o_base[row_g * params.o_row_stride + d] = rO(v, mi, ni);
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool Is_causal, typename KernelTraits = SpargeKernelTraits<64, 64, 128, 4>>
void run_sparge_qk_fwd_kernel(const SpargeFwdParams& params, cudaStream_t stream) {
    constexpr int kNThreads = KernelTraits::kNThreads;
    constexpr int kBlockM = KernelTraits::kBlockM;
    constexpr int kBlockN = KernelTraits::kBlockN;
    constexpr int kHeadDim = KernelTraits::kHeadDim;
    const int smem_bytes =
        kBlockM * kHeadDim * (int)sizeof(typename KernelTraits::ElementQKCompute) +
        kBlockN * kHeadDim * (int)sizeof(typename KernelTraits::ElementQKCompute) +
        kBlockN * kHeadDim * (int)sizeof(typename KernelTraits::ElementVUse) +
        KernelTraits::kNWarps * (int)sizeof(float);

    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(sparge_qk_fwd_kernel<Is_causal, KernelTraits>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        smem_attr_set = true;
    }

    dim3 grid(cute::ceil_div(params.seqlen_q, kBlockM), params.h_q, params.batch);
    sparge_qk_fwd_kernel<Is_causal, KernelTraits>
        <<<grid, kNThreads, smem_bytes, stream>>>(params);
}

} // namespace sparge_attn