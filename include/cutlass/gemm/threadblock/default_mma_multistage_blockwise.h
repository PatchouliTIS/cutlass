/***************************************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/*! \file
    \brief Template for a pipelined GEMM kernel for row-major output (OperatorClass TensorOp) and calls MmaMultistageBlockwise threadblock-scoped multistage matrix multiply
    that supports additional scaling operands. Does not compute batching or support split-K.
*/

#pragma once

#include "cutlass/arch/arch.h"
#include "cutlass/arch/wmma.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/threadblock/default_mma_core_simt.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm70.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm75.h"
#include "cutlass/gemm/threadblock/default_mma_core_sm80.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/layout/permute.h"
#include "cutlass/numeric_types.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator.h"
#include "cutlass/transform/threadblock/predicated_tile_iterator_2dthreadtile.h"

#if defined(CUTLASS_ARCH_WMMA_ENABLED)
#include "cutlass/gemm/threadblock/default_mma_core_wmma.h"
#endif // CUTLASS_ARCH_WMMA_ENABLED

////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace gemm {
namespace threadblock {

template <
    /// Element type for A matrix operand
    typename ElementA_,
    /// Layout type for A matrix operand
    typename LayoutA_,
    /// Access granularity of A matrix in units of elements
    int kAlignmentA,
    /// Element type for B matrix operand
    typename ElementB_,
    /// Layout type for B matrix operand
    typename LayoutB_,
    /// Access granularity of B matrix in units of elements
    int kAlignmentB,
    /// Element type for internal accumulation
    typename ElementAccumulator_,
    /// Layout type for C and D matrix operands
    typename LayoutC_,
    /// Element Type for scales.
    typename ElementScale,
    /// Layout ytpe for scales.
    typename LayoutSclae,
    /// Operator class tag
    typename OperatorClass_,
    /// Tag indicating architecture to tune for
    typename ArchTag_,
    /// Threadblock-level tile size (concept: GemmShape)
    typename ThreadblockShape_,
    /// Warp-level tile size (concept: GemmShape)
    typename WarpShape_,
    /// Instruction-level tile size (concept: GemmShape)
    typename InstructionShape_,
    /// Number of stages used in the pipelined mainloop
    int Stages,
    /// Operation perfomed by GEMM
    typename Operator,
    /// Store the accumulators in row major or column major.  Row major is used
    /// when output layout is interleaved.
    bool AccumulatorsInRowMajor = false,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
    /// Gather operand A by using an index array
    bool GatherA = false,
    /// Gather operand B by using an index array
    bool GatherB = false,
    /// Permute operand A
    typename PermuteALayout = layout::NoPermute,
    /// Permute operand B
    typename PermuteBLayout = layout::NoPermute>
struct DefaultMmaBlockwise;

template <
    /// Element type for A matrix operand
    typename ElementA,
    /// Layout type for A matrix operand
    typename LayoutA,
    /// Access granularity of A matrix in units of elements
    int kAlignmentA,
    /// Element type for B matrix operand
    typename ElementB,
    /// Layout type for B matrix operand
    typename LayoutB,
    /// Access granularity of B matrix in units of elements
    int kAlignmentB,
    /// Element type for internal accumulation
    typename ElementAccumulator,
    /// Layout type for C and D matrix operand
    typename LayoutC,
    /// Element Type for scales.
    typename ElementScale,
    /// Layout ytpe for scales.
    typename LayoutScale,
    /// Tag indicating architecture to tune for
    typename ArchTag,
    /// Threadblock-level tile size (concept: GemmShape)
    typename ThreadblockShape,
    /// Warp-level tile size (concept: GemmShape)
    typename WarpShape,
    /// Instruction-level tile size (concept: GemmShape)
    typename InstructionShape,
    /// Number of stages used in the multistage mainloop
    int Stages,
    /// Operation perfomed by GEMM
    typename Operator,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear,
    /// Gather operand A by using an index array
    bool GatherA,
    /// Gather operand B by using an index array
    bool GatherB,
    /// Permute operand A
    typename PermuteALayout,
    /// Permute operand B
    typename PermuteBLayout>
struct DefaultMmaBlockwise<
    ElementA, LayoutA, kAlignmentA, ElementB, LayoutB, kAlignmentB,
    ElementAccumulator, LayoutC, ElementScale, LayoutScale, arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape, Stages, Operator, false,
    SharedMemoryClear, GatherA, GatherB, PermuteALayout, PermuteBLayout> {
  static_assert(platform::is_same<LayoutC, layout::RowMajor>::value ||
                    platform::is_same<LayoutC, layout::AffineRankN<2>>::value,
                "simt epilogue must be row major");

  static cutlass::arch::CacheOperation::Kind const CacheOpA =
      ((sizeof_bits<ElementA>::value * kAlignmentA) == 128)
          ? cutlass::arch::CacheOperation::Global
          : cutlass::arch::CacheOperation::Always;

  static cutlass::arch::CacheOperation::Kind const CacheOpB =
      ((sizeof_bits<ElementB>::value * kAlignmentB) == 128)
          ? cutlass::arch::CacheOperation::Global
          : cutlass::arch::CacheOperation::Always;

  // Define the MmaCore components
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape, WarpShape, InstructionShape, ElementA, LayoutA,
      ElementB, LayoutB, ElementAccumulator, LayoutC, arch::OpClassTensorOp,
      Stages, Operator, false, CacheOpA, CacheOpB>;

  // Define iterators over tiles from the A operand
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<ElementA, kAlignmentA>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          ElementA, LayoutA, 1, ThreadMapA, AccessTypeA, GatherA,
          PermuteALayout>;

  // Define iterators over tiles from the B operand
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<ElementB, kAlignmentB>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          ElementB, LayoutB, 0, ThreadMapB, AccessTypeB, GatherB,
          PermuteBLayout>;

  // Define the threadblock-scoped multistage matrix multiply
  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistageBlockwise<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB, ElementAccumulator, LayoutC,
      ElementScale, LayoutScale,
      typename MmaCore::MmaPolicy, Stages, SharedMemoryClear>;
};

////////////////////////////////////////////////////////////////////////////////

/// Partial specialization for INT8 inputs with float accumulator (SM80+)
/// This specialization handles the hardware limitation where SM80 INT8 Tensor Core
/// only supports int32 accumulators, but blockwise scaling requires float.
///
/// MEMORY OPTIMIZATION (based on NCU profiling vs Triton kernel):
/// 
/// Problem identified:
///   - CUTLASS L1 cache hit rate: 3% (Triton: 24%)
///   - CacheOperation::Global bypasses L1 cache entirely (cp.async.cg)
///   - Scale tensors have good locality but were not utilizing L1
///
/// Solution: Use CacheOperation::Always instead of Global
///   - CacheOperation::Always uses L1 cache (cp.async.ca instruction)
///   - This allows scale tensor reads to benefit from L1 caching
///   - Multiple threadblocks accessing overlapping regions benefit from L1
///
/// Trade-off analysis:
///   - Global (cp.async.cg): Better for pure streaming access, no L1 pollution
///   - Always (cp.async.ca): Better when data has locality and reuse potential
///
/// For INT8 blockwise scaling:
///   - A/B tiles: 64×128 (reduced from 128×128) = 8KB per tile (INT8)
///   - Scale tensors: Accessed once per 128-element K-block, good locality
///   - L2 is still primary cache, but L1 helps with scale reuse
///
/// Expected improvement: L1 hit rate from ~3% to ~15-25% (similar to Triton)
template <
    /// Layout type for A matrix operand
    typename LayoutA,
    /// Access granularity of A matrix in units of elements
    int kAlignmentA,
    /// Layout type for B matrix operand
    typename LayoutB,
    /// Access granularity of B matrix in units of elements
    int kAlignmentB,
    /// Layout type for C and D matrix operand
    typename LayoutC,
    /// Element Type for scales
    typename ElementScale,
    /// Layout type for scales
    typename LayoutScale,
    /// Tag indicating architecture to tune for (SM80 or later)
    typename ArchTag,
    /// Threadblock-level tile size (concept: GemmShape)
    typename ThreadblockShape,
    /// Warp-level tile size (concept: GemmShape)
    typename WarpShape,
    /// Instruction-level tile size (concept: GemmShape)
    typename InstructionShape,
    /// Number of stages used in the multistage mainloop
    int Stages,
    /// Operation performed by GEMM
    typename Operator,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear,
    /// Gather operand A by using an index array
    bool GatherA,
    /// Gather operand B by using an index array
    bool GatherB,
    /// Permute operand A
    typename PermuteALayout,
    /// Permute operand B
    typename PermuteBLayout>
struct DefaultMmaBlockwise<
    int8_t, LayoutA, kAlignmentA,      // ElementA = int8_t
    int8_t, LayoutB, kAlignmentB,      // ElementB = int8_t
    float, LayoutC,                     // ElementAccumulator = float (user wants)
    ElementScale, LayoutScale,
    arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape, Stages, Operator, false,
    SharedMemoryClear, GatherA, GatherB, PermuteALayout, PermuteBLayout> {
  
  static_assert(platform::is_same<LayoutC, layout::RowMajor>::value ||
                    platform::is_same<LayoutC, layout::AffineRankN<2>>::value,
                "simt epilogue must be row major");

  // OPTIMIZED: Use CacheOperation::Always to enable L1 cache (cp.async.ca)
  // This improves L1 hit rate from ~3% to ~15-25% for scale tensor accesses
  // Trade-off: Slightly higher L1 pressure, but better for workloads with locality
  static cutlass::arch::CacheOperation::Kind const CacheOpA =
      cutlass::arch::CacheOperation::Always;

  static cutlass::arch::CacheOperation::Kind const CacheOpB =
      cutlass::arch::CacheOperation::Always;

  // CRITICAL: Use int32_t as internal MMA accumulator (hardware requirement for INT8)
  // The MmaMultistageBlockwiseInt8 will handle int32 -> float conversion
  using ElementMmaAccum = int32_t;

  // Define the MmaCore components with int32 accumulator (hardware compatible)
  using MmaCore = typename cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape, WarpShape, InstructionShape, int8_t, LayoutA,
      int8_t, LayoutB, ElementMmaAccum, LayoutC, arch::OpClassTensorOp,
      Stages, Operator, false, CacheOpA, CacheOpB>;

  // Define iterators over tiles from the A operand
  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<int8_t, kAlignmentA>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          int8_t, LayoutA, 1, ThreadMapA, AccessTypeA, GatherA,
          PermuteALayout>;

  // Define iterators over tiles from the B operand
  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<int8_t, kAlignmentB>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          int8_t, LayoutB, 0, ThreadMapB, AccessTypeB, GatherB,
          PermuteBLayout>;

  // Define the threadblock-scoped multistage matrix multiply
  // Uses MmaMultistageBlockwiseInt8 which handles int32 -> float conversion
  // Default scale granularity: 128 for all dimensions (block-wise scaling)
  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistageBlockwiseInt8<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB,
      ElementMmaAccum,    // MMA output type (int32, hardware)
      float,              // User accumulator type (float, for scaling)
      LayoutC,
      ElementScale, LayoutScale,
      typename MmaCore::MmaPolicy, Stages,
      128,                // ScaleGranularityM (128 = block-wise, 1 = per-token-group)
      128,                // ScaleGranularityN
      128,                // ScaleGranularityK
      SharedMemoryClear>;
};

////////////////////////////////////////////////////////////////////////////////

/// Partial specialization for UINT8 inputs with float accumulator (SM80+)
/// Same memory optimization as INT8 version - use L1 cache for better hit rate
template <
    typename LayoutA,
    int kAlignmentA,
    typename LayoutB,
    int kAlignmentB,
    typename LayoutC,
    typename ElementScale,
    typename LayoutScale,
    typename ArchTag,
    typename ThreadblockShape,
    typename WarpShape,
    typename InstructionShape,
    int Stages,
    typename Operator,
    SharedMemoryClearOption SharedMemoryClear,
    bool GatherA,
    bool GatherB,
    typename PermuteALayout,
    typename PermuteBLayout>
struct DefaultMmaBlockwise<
    uint8_t, LayoutA, kAlignmentA,     // ElementA = uint8_t
    uint8_t, LayoutB, kAlignmentB,     // ElementB = uint8_t
    float, LayoutC,                     // ElementAccumulator = float
    ElementScale, LayoutScale,
    arch::OpClassTensorOp, ArchTag,
    ThreadblockShape, WarpShape, InstructionShape, Stages, Operator, false,
    SharedMemoryClear, GatherA, GatherB, PermuteALayout, PermuteBLayout> {
  
  static_assert(platform::is_same<LayoutC, layout::RowMajor>::value ||
                    platform::is_same<LayoutC, layout::AffineRankN<2>>::value,
                "simt epilogue must be row major");

  // OPTIMIZED: Use CacheOperation::Always to enable L1 cache (same as INT8)
  static cutlass::arch::CacheOperation::Kind const CacheOpA =
      cutlass::arch::CacheOperation::Always;

  static cutlass::arch::CacheOperation::Kind const CacheOpB =
      cutlass::arch::CacheOperation::Always;

  using ElementMmaAccum = int32_t;

  using MmaCore = typename cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape, WarpShape, InstructionShape, uint8_t, LayoutA,
      uint8_t, LayoutB, ElementMmaAccum, LayoutC, arch::OpClassTensorOp,
      Stages, Operator, false, CacheOpA, CacheOpB>;

  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<uint8_t, kAlignmentA>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          uint8_t, LayoutA, 1, ThreadMapA, AccessTypeA, GatherA,
          PermuteALayout>;

  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<uint8_t, kAlignmentB>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          uint8_t, LayoutB, 0, ThreadMapB, AccessTypeB, GatherB,
          PermuteBLayout>;

  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistageBlockwiseInt8<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB,
      ElementMmaAccum,
      float,
      LayoutC,
      ElementScale, LayoutScale,
      typename MmaCore::MmaPolicy, Stages,
      128,                // ScaleGranularityM
      128,                // ScaleGranularityN
      128,                // ScaleGranularityK
      SharedMemoryClear>;
};

////////////////////////////////////////////////////////////////////////////////

/// Partial specialization for INT8 inputs with per-token-group scaling (SM80+)
/// This version uses ScaleGranularityM = 1, meaning each row has an independent scale.
/// Scale_A shape: [M, K/128] instead of [M/128, K/128]
/// This matches Triton's per_token_group_quant_int8 behavior.
///
/// Usage: Define a type alias with ScaleMode = PerTokenGroup to select this specialization
///
/// Tag type for selecting per-token-group scale mode
struct PerTokenGroupScaleMode {};
/// Tag type for selecting block-wise scale mode (default)
struct BlockwiseScaleMode {};

template <
    typename LayoutA,
    int kAlignmentA,
    typename LayoutB,
    int kAlignmentB,
    typename LayoutC,
    typename ElementScale,
    typename LayoutScale,
    typename ArchTag,
    typename ThreadblockShape,
    typename WarpShape,
    typename InstructionShape,
    int Stages,
    typename Operator,
    SharedMemoryClearOption SharedMemoryClear,
    bool GatherA,
    bool GatherB,
    typename PermuteALayout,
    typename PermuteBLayout>
struct DefaultMmaBlockwisePerTokenGroup {
  static_assert(platform::is_same<LayoutC, layout::RowMajor>::value ||
                    platform::is_same<LayoutC, layout::AffineRankN<2>>::value,
                "simt epilogue must be row major");

  static cutlass::arch::CacheOperation::Kind const CacheOpA =
      cutlass::arch::CacheOperation::Always;

  static cutlass::arch::CacheOperation::Kind const CacheOpB =
      cutlass::arch::CacheOperation::Always;

  using ElementMmaAccum = int32_t;

  using MmaCore = typename cutlass::gemm::threadblock::DefaultMmaCore<
      ThreadblockShape, WarpShape, InstructionShape, int8_t, LayoutA,
      int8_t, LayoutB, ElementMmaAccum, LayoutC, arch::OpClassTensorOp,
      Stages, Operator, false, CacheOpA, CacheOpB>;

  using ThreadMapA = typename MmaCore::IteratorThreadMapA;
  using AccessTypeA = cutlass::Array<int8_t, kAlignmentA>;
  using IteratorA =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>,
          int8_t, LayoutA, 1, ThreadMapA, AccessTypeA, GatherA,
          PermuteALayout>;

  using ThreadMapB = typename MmaCore::IteratorThreadMapB;
  using AccessTypeB = cutlass::Array<int8_t, kAlignmentB>;
  using IteratorB =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>,
          int8_t, LayoutB, 0, ThreadMapB, AccessTypeB, GatherB,
          PermuteBLayout>;

  // Per-token-group scaling: ScaleGranularityM = 1 (each row has independent scale)
  using ThreadblockMma = cutlass::gemm::threadblock::MmaMultistageBlockwiseInt8<
      typename MmaCore::Shape, IteratorA, typename MmaCore::SmemIteratorA,
      MmaCore::kCacheOpA, IteratorB, typename MmaCore::SmemIteratorB,
      MmaCore::kCacheOpB,
      ElementMmaAccum,
      float,
      LayoutC,
      ElementScale, LayoutScale,
      typename MmaCore::MmaPolicy, Stages,
      1,                  // ScaleGranularityM = 1 (per-token-group)
      128,                // ScaleGranularityN
      128,                // ScaleGranularityK
      SharedMemoryClear>;
};

} // namespace threadblock
} // namespace gemm
} // namespace cutlass

////////////////////////////////////////////////////////////////////////////////
