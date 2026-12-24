/******************************************************************************
 * Copyright (c) 2025 by SpargeAttention team.
 * Licensed under the Apache License, Version 2.0 (the "License").
 *
 * SpargeAttention-Mars kernel traits: 64-lane-warp tiled MMA over the SDK
 * hctlass 16x16x16 atoms, plain row-major smem tiles (correctness-first; the
 * Mars GPU allows 64KB smem per block and the tiles here fit with margin).
 ******************************************************************************/

#pragma once

#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "cute/tensor.hpp"

namespace sparge_attn {

using namespace cute;

// QK^T always runs on the FP16 MMA atom: the int8 sources are dequantized to
// FP16 exactly (int8 values are exactly representable in FP16, and the
// FP32-accumulator MMA computes the products exactly, so the QK result is the
// bit-exact integer contraction — identical to a native int8-MMA path).
// The PV MMA atom is FP16 (V is FP16 on this path).
template<int kBlockM_, int kBlockN_, int kHeadDim_, int kNWarps_>
struct SpargeKernelTraits {
    using ElementQKIn = int8_t;               // quantized Q/K source
    using ElementQKCompute = hctlass::half_t; // QK smem + MMA element (dequantized)
    using ElementVIn = hctlass::half_t;       // V source (fp16)
    using ElementVUse = hctlass::half_t;      // PV smem + MMA element
    using ElementOut = hctlass::half_t;       // output element
    using ElementAccum = float;
    using index_t = int64_t;

    static constexpr int kBlockM = kBlockM_;
    static constexpr int kBlockN = kBlockN_;
    static constexpr int kHeadDim = kHeadDim_;
    static constexpr int kNWarps = kNWarps_;
    static constexpr int kNThreads = kNWarps * 64;  // htcore warps are 64 lanes

    static_assert(kHeadDim == 128, "SpargeAttention-Mars fwd supports head_dim=128 only");
    static_assert(kBlockM % (kNWarps * 16) == 0);
    static_assert(kBlockN % 16 == 0);

    using MMA_Atom_QK = MMA_Atom<HPCC_16x16x16_F32F16F16F32>;
    using MMA_Atom_PV = MMA_Atom<HPCC_16x16x16_F32F16F16F32>;

    using ValLayoutMNK = Layout<Shape<_1, _1, _1>>;

    // kNWarps warps stacked along M (each warp owns a 16-row slab)
    using TiledMmaQK = TiledMMA<MMA_Atom_QK, Layout<Shape<Int<kNWarps>, _1, _1>>, ValLayoutMNK>;
    using TiledMmaPV = TiledMMA<MMA_Atom_PV, Layout<Shape<Int<kNWarps>, _1, _1>>, ValLayoutMNK>;

    // Plain row-major smem tiles: [rows, kHeadDim], K/D contiguous.
    using SmemLayoutQK = Layout<Shape<Int<kBlockM>, Int<kHeadDim>>,
                                Stride<Int<kHeadDim>, _1>>;
    using SmemLayoutKV = Layout<Shape<Int<kBlockN>, Int<kHeadDim>>,
                                Stride<Int<kHeadDim>, _1>>;
    // Transposed view of the V tile for the PV B-operand: V^T [kHeadDim, kBlockN]
    // with the contraction mode (kBlockN) strided — element V[n, d] sits at n*kHeadDim+d.
    using SmemLayoutVTransposed = Layout<Shape<Int<kHeadDim>, Int<kBlockN>>,
                                         Stride<_1, Int<kHeadDim>>>;

    using SmemCopyAtomQK = Copy_Atom<DefaultCopy, ElementQKCompute>;
    using SmemCopyAtomV = Copy_Atom<DefaultCopy, ElementVUse>;
};

} // namespace sparge_attn