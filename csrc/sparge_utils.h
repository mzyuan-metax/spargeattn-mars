/******************************************************************************
 * Copyright (c) 2025 by SpargeAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SpargeAttention-Mars: device-side helpers for the block-sparse quantized
 * attention kernel. Row-reduction / fragment-relayout / convert patterns follow
 * the FlashAttention-2 cute kernel family as ported to the Mars HTHPCC (hpcc)
 * stack (64-lane warps, native 16x16x16 MMA atoms from the SDK hctlass/cute).
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include <hctlass/hctlass.h>
#include <hctlass/array.h>
#include <hctlass/numeric_types.h>
#include <hctlass/numeric_conversion.h>

namespace sparge_attn {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// htcore 64-lane warp row reduction: in the 16x16x16 MMA fragment each row is
// spread across lanes {r, r+16, r+32, r+48} (4 column segments of 4 values
// each). Reduce across those lanes with xor offsets 48/32/16 (each reaches the
// other 3 row-mates).
struct Partialreduce64 {
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        auto x1 = __shfl_xor_sync(uint64_t(-1), x, 48);
        auto x2 = __shfl_xor_sync(uint64_t(-1), x, 32);
        auto x3 = __shfl_xor_sync(uint64_t(-1), x, 16);
        return op(op(op(x, x1), x2), x3);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// Thread-local reduce over the fragment's value modes, then the full cross-lane
// row reduce (Partialreduce64). After this, all 4 lanes sharing a row hold the
// identical reduced value.
template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    #pragma unroll
    for (int mi = 0; mi < size<1>(tensor); mi++) {
        summary(mi) = zero_init ? tensor(_0{}, mi, _0{}) : op(summary(mi), tensor(_0{}, mi, _0{}));
        #pragma unroll
        for (int v = 0; v < size<0>(tensor); v++) {
            if (v > 0) { summary(mi) = op(summary(mi), tensor(v, mi, _0{})); }
        }
        #pragma unroll
        for (int ni = 1; ni < size<2>(tensor); ni++) {
            summary(mi) = op(summary(mi), tensor(_0{}, mi, ni));
            #pragma unroll
            for (int v = 1; v < size<0>(tensor); v++) {
                summary(mi) = op(summary(mi), tensor(v, mi, ni));
            }
        }
    }
    #pragma unroll
    for (int mi = 0; mi < size<1>(summary); mi++) {
        summary(mi) = Partialreduce64::run(summary(mi), op);
    }
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
    MaxOp<float> max_op;
    reduce_<zero_init>(tensor, max, max_op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
    SumOp<float> sum_op;
    reduce_<zero_init>(tensor, sum, sum_op);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// QK^T GEMM: smem -> register fragments, then MMA over the K mode.
template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB>
__forceinline__ __device__ void gemm(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                            Tensor4 const& tCsB, TiledMma tiled_mma,
                            TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                            ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

// PV GEMM: A (P) already in registers, B (V transposed) from smem.
template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
__forceinline__ __device__ void gemm_rs(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                               TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                               ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert acc_layout from (MMA=4, MMA_M, MMA_N) to the A-operand fragment layout.
// htcore 16x16x16: ALayout == CLayout, so the accumulator fragment is directly
// usable as the A-operand (the NVIDIA m16n8k16 reshape does not apply).
template<typename MMA_traits, typename Layout>
__forceinline__ __device__ auto convert_layout_acc_Aregs(Layout acc_layout) {
    (void)acc_layout;
    return acc_layout;
};

// Element-wise type conversion of a register fragment (owning result — the
// upstream "view into a local" pattern dangles under htcc/clang).
template<typename To_type, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    hctlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    auto frag = convert_op(*reinterpret_cast<const hctlass::Array<From_type, numel> *>(tensor.data()));
    Tensor owned = make_tensor<To_type>(tensor.layout());
    To_type* owned_buf = owned.data();
    #pragma unroll
    for (int i = 0; i < numel; i++) { owned_buf[i] = frag[i]; }
    return owned;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Quantized-source -> FP16 dequantization used when filling the QK smem tiles.
// int8 values (-128..127) are exactly representable in fp16, and the FP32
// accumulator MMA computes the products exactly, so the QK result is the
// bit-exact integer contraction (identical to a native int8-MMA path).
template<typename ElementQKIn>
__device__ __forceinline__ hctlass::half_t dequant_to_half(ElementQKIn v) {
    if constexpr (std::is_same_v<ElementQKIn, int8_t>) {
        return hctlass::half_t((float)(int)v);
    } else {
        static_assert(sizeof(ElementQKIn) == 0, "unsupported QK source dtype");
    }
}

} // namespace sparge_attn