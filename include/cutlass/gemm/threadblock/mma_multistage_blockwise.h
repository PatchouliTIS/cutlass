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
    \brief Template for a double-buffered threadblock-scoped GEMM kernel that performs blockwise 
    scaling dequantization in the MMA for input matrices A and B.
*/

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/threadblock/mma_base.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/gemm/threadblock/mma_multistage.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace gemm {
namespace threadblock {

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Structure to compute the matrix product targeting CUDA cores and SIMT math
/// instructions.
template <
    /// Size of the Gemm problem - concept: gemm::GemmShape<>
    typename Shape_,
    /// Iterates over tiles of A operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorA_,
    /// Iterates over tiles of A operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorA_,
    /// Cache operation for operand A
    cutlass::arch::CacheOperation::Kind CacheOpA,
    /// Iterates over tiles of B operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorB_,
    /// Iterates over tiles of B operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorB_,
    /// Cache operation for operand B
    cutlass::arch::CacheOperation::Kind CacheOpB,
    /// Data type of accumulator matrix
    typename ElementC_,
    /// Data type of accumulator matrix
    typename LayoutC_,
    /// Element Type for for the scalesl
    typename ElementScale_,
    /// Layout for the scales.
    typename LayoutScale_,
    /// Policy describing tuning details (concept: MmaPolicy)
    typename Policy_,
    /// Number of stages,
    int Stages,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
    /// Used for partial specialization
    typename Enable = bool>
class MmaMultistageBlockwise : public MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                                IteratorB_, SmemIteratorB_, CacheOpB,
                                ElementC_, LayoutC_, Policy_, Stages,
                                SharedMemoryClear, Enable> {
public:
  ///< Base class
  using Base = MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                            IteratorB_, SmemIteratorB_, CacheOpB,
                            ElementC_, LayoutC_, Policy_, Stages,
                            SharedMemoryClear, Enable>;
  ///< Size of the Gemm problem - concept: gemm::GemmShape<>
  using Shape = Shape_;
  ///< Iterates over tiles of A operand in global memory
  using IteratorA = IteratorA_;
  ///< Iterates over tiles of B operand in global memory
  using IteratorB = IteratorB_;
  ///< Data type of accumulator matrix
  using ElementC = ElementC_;
  ///< Layout of accumulator matrix
  using LayoutC = LayoutC_;
  /// Data type of scales
  using ElementScale = ElementScale_;
  /// Layout Type of Scales.
  using LayoutScale = LayoutScale_;
  ///< Policy describing tuning details
  using Policy = Policy_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

  //
  // Dependent types
  //

  /// Fragment of accumulator tile
  using FragmentC = typename Policy::Operator::FragmentC;

  /// Warp-level Mma
  using Operator = typename Policy::Operator;

  /// Minimum architecture is Sm80 to support cp.async
  using ArchTag = arch::Sm80;

  /// Complex transform on A operand
  static ComplexTransform const kTransformA = Operator::kTransformA;

  /// Complex transform on B operand
  static ComplexTransform const kTransformB = Operator::kTransformB;

  // Reference to the canonical MmaMultistage specialization with identical
  // template arguments.  This enables us to reuse its helper structures
  // (Detail and PipeState) without redefining them here.
  using BaseMma = MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                                IteratorB_, SmemIteratorB_, CacheOpB,
                                ElementC_, LayoutC_, Policy_, Stages,
                                SharedMemoryClear, Enable>;

  /// Internal structure exposed for introspection (aliased from BaseMma).
  using Detail = typename BaseMma::Detail;

  // Bring selected base-class helpers into scope so that calls like
  // advance_smem_read_stage() resolve correctly in a dependent-name
  // context where two-phase lookup would otherwise ignore the base
  // class.
  using Base::advance_smem_read_stage;
  using Base::advance_smem_write_stage;
  using Base::copy_tiles_and_advance;
  using Base::prologue;
  using Base::gmem_wait;
  using Base::wind_down;

private:
  // Pipeline state structure reused from the canonical multistage kernel.
  using PipeState = typename BaseMma::PublicPipeState;

private:
  //
  // Data members
  //

  /// Warp-level MMA operator
  Operator warp_mma_;

public:
  /// Construct from tensor references
  CUTLASS_DEVICE
  MmaMultistageBlockwise(
      ///< Shared storage needed for internal use by threadblock-scoped GEMM
      typename Base::SharedStorage &shared_storage,
      ///< ID within the threadblock
      int thread_idx,
      ///< ID of warp
      int warp_idx,
      ///< ID of each thread within a warp
      int lane_idx)
      : Base(shared_storage, thread_idx, warp_idx, lane_idx)
  {
    // All per-warp iterator adjustments are handled by the base-class
    // constructor, so no additional work is required here.
  }

  /// Perform a threadblock mainloop iteration of matrix multiply-accumulate
  CUTLASS_DEVICE
  void mac_loop_iter(
      PipeState &pipe_state, ///< [in|out] loop-carried pipeline state
      FragmentC &accum,      ///< [in|out] destination accumulator tile
      IteratorA &iterator_A, ///< [in|out] iterator over A operand in global memory
      IteratorB &iterator_B, ///< [in|out] iterator over B operand in global memory
      int &gemm_k_iterations,
      cutlass::TensorRef<ElementScale, LayoutScale> scale_A, // blockwise scale tensor for A
      cutlass::TensorRef<ElementScale, LayoutScale> scale_B,     // blockwise scale tensor for B
      int k_iter_idx,  ///< current K-block index processed by this iteration
      int block_m_idx, ///< threadblock index along M dimension (row)
      int block_n_idx) ///< threadblock index along N dimension (col)
  {
    // Unroll the warp-level MMA tiles of a threadblock's mainloop iteration
    CUTLASS_PRAGMA_UNROLL
    for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations;
         ++warp_mma_k) {

      //  Load the next warp-tile's A fragment from shared memory
      this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2]);
      ++this->warp_tile_iterator_A_;

      // Load the next warp-tile's B fragment from shared memory
      this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      ++this->warp_tile_iterator_B_;

      // Except for the first warp-tile, all warp-tiles convert their incoming shared memory fragments as necessary
      if (warp_mma_k > 0) {
        warp_mma_.transform(pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
            pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
            pipe_state.warp_loaded_frag_A_[warp_mma_k % 2],
            pipe_state.warp_loaded_frag_B_[warp_mma_k % 2]);
      }

      // Compute scale factor for the current (M-tile, N-tile, K-tile) triple.
      // The K-tile index used for scaling must not exceed the allocated range
      // of the scale tensors.  This situation can arise in the prologue /
      // epilogue iterations of the multistage pipeline when the software
      // pipeline executes Stages-1 extra iterations with gemm_k_iterations < 0.

      int ldA = int(scale_A.layout().stride(0));
      int k_block_idx = k_iter_idx;
      if (k_block_idx >= ldA) {
        k_block_idx = ldA - 1;
      }

      float scale_factor = scale_A.at({block_m_idx, k_block_idx}) *
                           scale_B.at({block_n_idx, k_block_idx});

      // Perform MMA into a temporary fragment (unscaled)
      FragmentC delta;
      FragmentC zero_frag;
      zero_frag.clear();

      warp_mma_(delta, pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
                pipe_state.warp_transformed_frag_B_[warp_mma_k % 2], zero_frag);

      // Apply dequantization scaling
      CUTLASS_PRAGMA_UNROLL
      for (int el = 0; el < FragmentC::kElements; ++el) {
        delta[el] *= scale_factor;
      }

      // Accumulate the scaled contribution
      plus<FragmentC> plus_accum;

      if (Detail::kStagedAccumulation) {
        pipe_state.tmp_accum_ = plus_accum(pipe_state.tmp_accum_, delta);

        if (warp_mma_k == 0) {
          accum = plus_accum(accum, pipe_state.tmp_accum_);
          pipe_state.tmp_accum_.clear();
        }
      } else {
        accum = plus_accum(accum, delta);
      }

      // Except for the last warp-tile, all warp-tiles issue their share of
      // global->shared fragment copies
      if (warp_mma_k < Base::kWarpGemmIterations - 1) {
        int group_start_iteration_A, group_start_iteration_B;
        group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
        group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

        copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                               group_start_iteration_B);
      }

      // The second-to-last warp-tile also:
      //   - performs the last warp-tile's share of global->shared fragment
      //   copies
      //   - moves to the next global fetch stage
      if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
        // Performs the last warp-tile's share of global->shared fragment copies
        int group_start_iteration_A =
            (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
        int group_start_iteration_B =
            (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

        copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                               group_start_iteration_B);

        // Inserts a memory fence between stages of cp.async instructions.
        cutlass::arch::cp_async_fence();

        // Wait until we have at least one completed global fetch stage
        gmem_wait();

        // Move to the next global fetch stage
        advance_smem_write_stage(iterator_A, iterator_B);
        advance_smem_read_stage();

        // Disable global fetching when done with global fetch iterations
        --gemm_k_iterations;
        iterator_A.clear_mask(gemm_k_iterations == 0);
        iterator_B.clear_mask(gemm_k_iterations == 0);
      }

      // The last warp-tile also converts the shared memory fragments used by
      // the first warp-tile of the next iteration, if necessary (so we can
      // immediately start issuing MMA instructions at the top of the loop )
      if (warp_mma_k + 1 == Base::kWarpGemmIterations) {
        warp_mma_.transform(
            pipe_state.warp_transformed_frag_A_[(warp_mma_k + 1) % 2],
            pipe_state.warp_transformed_frag_B_[(warp_mma_k + 1) % 2],
            pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
            pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      }
    }
  }

  /// Perform the specified number of threadblock mainloop iterations of matrix
  /// multiply-accumulate.  Assumes prologue has been initiated.
  CUTLASS_DEVICE
  void gemm_iters(
      int gemm_k_iterations, ///< number of threadblock mainloop iterations
      FragmentC &accum,      ///< [in|out] accumulator tile
      IteratorA &iterator_A, ///< [in|out] iterator over A operand in global memory
      IteratorB &iterator_B,
      cutlass::TensorRef<ElementScale, LayoutScale> scale_A, // blockwise scale tensor for A
      cutlass::TensorRef<ElementScale, LayoutScale> scale_B, // blockwise scale tensor for B
      int block_m_idx,
      int block_n_idx) ///< [in|out] iterator over B operand in global memory
  {
    PipeState pipe_state;

    // Disable global fetching if done with global fetch iterations
    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);

    // Load first warp-tile's A fragment from shared memory
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[0]);
    ++this->warp_tile_iterator_A_;

    // Load first warp-tile's B fragment from shared memory
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[0]);
    ++this->warp_tile_iterator_B_;

    // Transform, if necessary, the first warp-tile's shared memory fragments
    warp_mma_.transform(pipe_state.warp_transformed_frag_A_[0],
                        pipe_state.warp_transformed_frag_B_[0],
                        pipe_state.warp_loaded_frag_A_[0],
                        pipe_state.warp_loaded_frag_B_[0]);

    if (Detail::kStagedAccumulation) {
      pipe_state.tmp_accum_.clear();
    }

    // Mainloop
    int k_iter_idx = 0;

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1); ++k_iter_idx) {
      mac_loop_iter(pipe_state, accum, iterator_A, iterator_B,
                    gemm_k_iterations, scale_A, scale_B, k_iter_idx,
                    block_m_idx, block_n_idx);
    }

    if (Detail::kStagedAccumulation) {
      plus<FragmentC> plus_accum;
      accum = plus_accum(accum, pipe_state.tmp_accum_);
    }

    // Commit and drain all pending and predicated cp.async pnz from the GEMM
    // mainloop
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  /// Perform a threadblock-scoped matrix multiply-accumulate
  CUTLASS_DEVICE
  void operator()(
      ///< problem size of GEMM
      int gemm_k_iterations,
      ///< destination accumulator tile
      FragmentC &accum,
      ///< iterator over A operand in global memory
      IteratorA iterator_A,
      ///< iterator over B operand in global memory
      IteratorB iterator_B,
      ///< initial value of accumulator
      FragmentC const &src_accum,
      cutlass::TensorRef<ElementScale, LayoutScale> scaleA,
      cutlass::TensorRef<ElementScale, LayoutScale> scaleB) {
    // Each scale element corresponds to a 128x128 tile along (M, K) for A and
    // (N, K) for B. Grid dimension  X enumerates threadblock tiles along M and
    // grid dimension Y along N when GemmIdentityThreadblockSwizzle is used with
    // the default N = 1 (tile = 1). Therefore,
    //   blockIdx.x -> tile index along the M dimension
    //   blockIdx.y -> tile index along the N dimension.

    constexpr int kScaleBlock = 128;
    // Row-wise block index for A (and output C/D) – one per 128 rows.
    int block_m_idx = (blockIdx.x * Shape::kM) / kScaleBlock;

    // Column-wise block index for B – one per 128 columns.  Note that each
    // threadblock processes Shape::kN columns, which may be < 128 (64 in this
    // kernel).  We therefore map two consecutive threadblock tiles onto the
    // same 128-wide scale block when Shape::kN < kScaleBlock.
    int block_n_idx = (blockIdx.y * Shape::kN) / kScaleBlock;

    // Prologue (start fetching iterations of global fragments into shared
    // memory)
    prologue(iterator_A, iterator_B, gemm_k_iterations);

    // Wait until we have at least one completed global fetch stage
    gmem_wait();

    // Initialize destination accumulators with source accumulators
    accum = src_accum;

    // Perform the MAC-iterations with blockwise dequantization
    gemm_iters(gemm_k_iterations, accum, iterator_A, iterator_B, scaleA, scaleB,
               block_m_idx, block_n_idx);
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Specialized MmaMultistageBlockwise for INT8 inputs with float accumulator.
/// This class handles the int32 -> float conversion required because SM80 INT8 Tensor Core
/// MMA instructions only support int32 accumulators, but blockwise scaling requires float.
///
/// Supports two scale modes:
/// 1. Block-wise scaling (ScaleGranularityM = kScaleBlockSize): Multiple rows share the same scale
///    - Scale_A shape: [M / ScaleGranularityM, K / ScaleGranularityK] = [mBlocks, kBlocks]
///    - Scale_B shape: [N / ScaleGranularityN, K / ScaleGranularityK] = [nBlocks, kBlocks]
///
/// 2. Per-token-group scaling (ScaleGranularityM = 1): Each row has independent scales
///    - Scale_A shape: [M, K / ScaleGranularityK] = [M, kBlocks]
///    - Scale_B shape: [N / ScaleGranularityN, K / ScaleGranularityK] = [nBlocks, kBlocks]
///    - This matches Triton's per_token_group_quant_int8 behavior
///
template <
    /// Size of the Gemm problem - concept: gemm::GemmShape<>
    typename Shape_,
    /// Iterates over tiles of A operand in global memory
    typename IteratorA_,
    /// Iterates over tiles of A operand in shared memory
    typename SmemIteratorA_,
    /// Cache operation for operand A
    cutlass::arch::CacheOperation::Kind CacheOpA,
    /// Iterates over tiles of B operand in global memory
    typename IteratorB_,
    /// Iterates over tiles of B operand in shared memory
    typename SmemIteratorB_,
    /// Cache operation for operand B
    cutlass::arch::CacheOperation::Kind CacheOpB,
    /// Data type of MMA output (int32 for INT8 inputs)
    typename ElementMmaC_,
    /// Data type of user accumulator (float for blockwise scaling)
    typename ElementAccumC_,
    /// Layout of accumulator matrix
    typename LayoutC_,
    /// Element Type for the scales
    typename ElementScale_,
    /// Layout for the scales
    typename LayoutScale_,
    /// Policy describing tuning details (concept: MmaPolicy)
    typename Policy_,
    /// Number of stages
    int Stages,
    /// Scale granularity for M dimension (1 = per-row, 128 = block-wise)
    int ScaleGranularityM_ = 128,
    /// Scale granularity for N dimension (typically 128)
    int ScaleGranularityN_ = 128,
    /// Scale granularity for K dimension (typically 128)
    int ScaleGranularityK_ = 128,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
    /// Used for partial specialization
    typename Enable = bool>
class MmaMultistageBlockwiseInt8 : public MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                                IteratorB_, SmemIteratorB_, CacheOpB,
                                ElementMmaC_, LayoutC_, Policy_, Stages,
                                SharedMemoryClear, Enable> {
public:
  ///< Base class
  using Base = MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                            IteratorB_, SmemIteratorB_, CacheOpB,
                            ElementMmaC_, LayoutC_, Policy_, Stages,
                            SharedMemoryClear, Enable>;
  ///< Size of the Gemm problem - concept: gemm::GemmShape<>
  using Shape = Shape_;
  ///< Iterates over tiles of A operand in global memory
  using IteratorA = IteratorA_;
  ///< Iterates over tiles of B operand in global memory
  using IteratorB = IteratorB_;
  ///< Data type of MMA output (int32)
  using ElementMmaC = ElementMmaC_;
  ///< Data type of user accumulator (float)
  using ElementAccumC = ElementAccumC_;
  ///< Layout of accumulator matrix
  using LayoutC = LayoutC_;
  /// Data type of scales
  using ElementScale = ElementScale_;
  /// Layout Type of Scales
  using LayoutScale = LayoutScale_;
  ///< Policy describing tuning details
  using Policy = Policy_;

  /// Scale granularity constants
  static constexpr int kScaleGranularityM = ScaleGranularityM_;
  static constexpr int kScaleGranularityN = ScaleGranularityN_;
  static constexpr int kScaleGranularityK = ScaleGranularityK_;

  /// Flag indicating per-token-group scaling mode (M granularity = 1)
  static constexpr bool kIsPerTokenGroupScale = (kScaleGranularityM == 1);

  /// Number of scale values needed per tile in M dimension
  /// When kIsPerTokenGroupScale is true, we need Shape::kM scales per tile
  /// When false, we need 1 scale per block (Shape::kM / kScaleGranularityM)
  static constexpr int kScaleMsPerTile = kIsPerTokenGroupScale ? Shape::kM : (Shape::kM / kScaleGranularityM);

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

  //
  // Dependent types
  //

  /// Fragment of MMA output (int32) - should be 128 elements for 64x64x128 warp tile
  using FragmentMmaC = typename Policy::Operator::FragmentC;

  // Debug: verify fragment size
  static_assert(FragmentMmaC::kElements > 4, 
      "FragmentMmaC should have more than 4 elements for warp tile accumulator");

  /// Fragment of user accumulator (float) - same number of elements as MMA output
  using FragmentC = Array<ElementAccumC, FragmentMmaC::kElements>;

  /// Internal warp-level MMA operator (uses int32 output)
  using InternalOperator = typename Policy::Operator;

  /// Get the actual arch-level MMA operator from InternalOperator (warp MMA)
  /// InternalOperator is MmaTensorOp, and MmaTensorOp::Policy::Operator is the arch-level MMA
  using ArchMmaOperator = typename InternalOperator::Policy::Operator;
  
  /// Arch-level MMA FragmentC (e.g., Array<int, 4> for INT8 16x8x32)
  using ArchFragmentC = typename ArchMmaOperator::FragmentC;
  
  /// Verify arch-level instruction shape is reasonable (should be 16x8x32 or similar, not 64x64x128)
  static_assert(ArchMmaOperator::Shape::kM <= 16 && ArchMmaOperator::Shape::kN <= 16,
                "ArchMmaOperator::Shape should be instruction-level (e.g. 16x8x32), not warp-level");

  /// Wrapper for arch-level MMA operator that exposes float accumulator types
  /// This is necessary because DefaultEpilogueTensorOp accesses Policy::Operator
  /// to configure epilogue iterators with the accumulator type.
  struct WrappedArchOperator {
    // Use arch-level instruction shape (e.g., 16x8x32), NOT warp-level shape!
    using Shape = typename ArchMmaOperator::Shape;
    
    // Override ElementC and FragmentC to float (user accumulator type)
    // Use arch-level fragment size (e.g., 4 elements for 16x8x32 INT8 MMA)
    using ElementC = ElementAccumC_;
    using FragmentC = Array<ElementAccumC_, ArchFragmentC::kElements>;
  };

  /// Wrapper policy that exposes the wrapped arch operator
  struct WrappedPolicy {
    using Operator = WrappedArchOperator;
    using OpDelta = typename InternalOperator::Policy::OpDelta;
    using MmaShape = typename Operator::Shape;
  };

  /// Wrapper operator type that exposes float accumulator to Epilogue
  /// This is necessary because DefaultEpilogueTensorOp uses Operator::ElementC
  /// and Operator::FragmentC to configure the epilogue iterators.
  struct Operator {
    using Shape = typename InternalOperator::Shape;
    using ElementA = typename InternalOperator::ElementA;
    using LayoutA = typename InternalOperator::LayoutA;
    using ElementB = typename InternalOperator::ElementB;
    using LayoutB = typename InternalOperator::LayoutB;
    
    // Override ElementC and FragmentC to float (user accumulator type)
    using ElementC = ElementAccumC_;
    using FragmentC = Array<ElementAccumC_, FragmentMmaC::kElements>;
    using LayoutC = LayoutC_;
    
    // Use wrapped policy that exposes float accumulator
    using Policy = WrappedPolicy;
    
    static ComplexTransform const kTransformA = InternalOperator::kTransformA;
    static ComplexTransform const kTransformB = InternalOperator::kTransformB;
  };

  /// Minimum architecture is Sm80 to support cp.async
  using ArchTag = arch::Sm80;

  /// Complex transform on A operand
  static ComplexTransform const kTransformA = Operator::kTransformA;

  /// Complex transform on B operand
  static ComplexTransform const kTransformB = Operator::kTransformB;

  // Reference to the canonical MmaMultistage specialization
  using BaseMma = MmaMultistage<Shape_, IteratorA_, SmemIteratorA_, CacheOpA,
                                IteratorB_, SmemIteratorB_, CacheOpB,
                                ElementMmaC_, LayoutC_, Policy_, Stages,
                                SharedMemoryClear, Enable>;

  /// Internal structure exposed for introspection
  using Detail = typename BaseMma::Detail;

  // Bring selected base-class helpers into scope
  using Base::advance_smem_read_stage;
  using Base::advance_smem_write_stage;
  using Base::copy_tiles_and_advance;
  using Base::prologue;
  using Base::gmem_wait;
  using Base::wind_down;

private:
  // Pipeline state structure - uses MMA output type (int32) for warp fragments
  // but user accumulator type (float) for tmp_accum_
  struct PipeState {

    using WarpLoadedFragmentA = typename InternalOperator::FragmentA;
    using WarpLoadedFragmentB = typename InternalOperator::FragmentB;
    using WarpTransformedFragmentA = typename InternalOperator::TransformedFragmentA;
    using WarpTransformedFragmentB = typename InternalOperator::TransformedFragmentB;

    /// Temporary accumulator to facilitate staged-accumulation (in user type: float)
    FragmentC tmp_accum_;

    /// Pair of A fragments used to overlap shared memory loads and math instructions
    WarpLoadedFragmentA warp_loaded_frag_A_[2];
    WarpTransformedFragmentA warp_transformed_frag_A_[2];

    /// Pair of B fragments used to overlap shared memory loads and math instructions
    WarpLoadedFragmentB warp_loaded_frag_B_[2];
    WarpTransformedFragmentB warp_transformed_frag_B_[2];
  };

private:
  //
  // Data members
  //

  /// Warp-level MMA operator (uses internal int32 accumulator)
  InternalOperator warp_mma_;

  /// Safe int32 to float converter using CUDA intrinsics (handles full int32 range)
  struct SafeInt32ToFloatConverter {
    CUTLASS_DEVICE
    FragmentC operator()(FragmentMmaC const &source) const {
      FragmentC result;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < FragmentMmaC::kElements; ++i) {
        result[i] = __int2float_rn(source[i]);
      }
      return result;
    }
  };

public:
  /// Construct from tensor references
  CUTLASS_DEVICE
  MmaMultistageBlockwiseInt8(
      ///< Shared storage needed for internal use by threadblock-scoped GEMM
      typename Base::SharedStorage &shared_storage,
      ///< ID within the threadblock
      int thread_idx,
      ///< ID of warp
      int warp_idx,
      ///< ID of each thread within a warp
      int lane_idx)
      : Base(shared_storage, thread_idx, warp_idx, lane_idx)
  {
    // All per-warp iterator adjustments are handled by the base-class constructor
  }

  /// Perform a threadblock mainloop iteration of matrix multiply-accumulate
  CUTLASS_DEVICE
  void mac_loop_iter(
      PipeState &pipe_state, ///< [in|out] loop-carried pipeline state
      FragmentC &accum,      ///< [in|out] destination accumulator tile (float)
      IteratorA &iterator_A, ///< [in|out] iterator over A operand in global memory
      IteratorB &iterator_B, ///< [in|out] iterator over B operand in global memory
      int &gemm_k_iterations,
      cutlass::TensorRef<ElementScale, LayoutScale> scale_A, // blockwise scale tensor for A
      cutlass::TensorRef<ElementScale, LayoutScale> scale_B, // blockwise scale tensor for B
      int k_iter_idx,  ///< current K-block index processed by this iteration
      int block_m_idx, ///< threadblock index along M dimension (row) OR base row index for per-token-group
      int block_n_idx) ///< threadblock index along N dimension (col)
  {
    // =========================================================================
    // SCALE MODES:
    // 
    // 1. Block-wise scale (kIsPerTokenGroupScale = false):
    //    - scale_A shape: [mBlocks, kBlocks], indexed by [block_m_idx, k_block_idx]
    //    - All rows in a tile share the same scale
    //    - Uses INT32 hardware accumulation (faster)
    //
    // 2. Per-token-group scale (kIsPerTokenGroupScale = true):
    //    - scale_A shape: [M, kBlocks], indexed by [row_idx, k_block_idx]
    //    - Each row has independent scale
    //    - Cannot use INT32 hardware accumulation (different scales per row)
    //    - Must apply scale per-element based on row position
    // =========================================================================

    // Compute K-block index for scale lookup
    int ldA = int(scale_A.layout().stride(0));
    int k_block_idx = k_iter_idx;
    if (k_block_idx >= ldA) {
      k_block_idx = ldA - 1;
    }

    // Scale B is always block-wise: indexed by [block_n_idx, k_block_idx]
    ElementAccumC scale_B_val = scale_B.at({block_n_idx, k_block_idx});

    if constexpr (!kIsPerTokenGroupScale) {
      // =====================================================================
      // BLOCK-WISE SCALE MODE (Original optimized path)
      // All rows in the tile share the same scale_A value
      // =====================================================================
      ElementAccumC scale_A_val = scale_A.at({block_m_idx, k_block_idx});
      ElementAccumC scale_factor = scale_A_val * scale_B_val;

      // INT32 accumulator for this K-block - uses hardware MMA accumulation!
      FragmentMmaC kblock_int32_accum;
      kblock_int32_accum.clear();

      // Unroll the warp-level MMA tiles of a threadblock's mainloop iteration
      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations;
           ++warp_mma_k) {

        // Load the next warp-tile's A fragment from shared memory
        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_A_;

        // Load the next warp-tile's B fragment from shared memory
        this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_B_;

        // Except for the first warp-tile, all warp-tiles convert their incoming shared memory fragments as necessary
        if (warp_mma_k > 0) {
          warp_mma_.transform(pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
              pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
              pipe_state.warp_loaded_frag_A_[warp_mma_k % 2],
              pipe_state.warp_loaded_frag_B_[warp_mma_k % 2]);
        }

        // OPTIMIZED: Perform MMA with INT32 hardware accumulation!
        warp_mma_(kblock_int32_accum, 
                  pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
                  pipe_state.warp_transformed_frag_B_[warp_mma_k % 2], 
                  kblock_int32_accum);

        // Except for the last warp-tile, all warp-tiles issue their share of
        // global->shared fragment copies
        if (warp_mma_k < Base::kWarpGemmIterations - 1) {
          int group_start_iteration_A, group_start_iteration_B;
          group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
          group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                                 group_start_iteration_B);
        }

        // The second-to-last warp-tile also:
        //   - performs the last warp-tile's share of global->shared fragment copies
        //   - moves to the next global fetch stage
        if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
          int group_start_iteration_A =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
          int group_start_iteration_B =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                                 group_start_iteration_B);

          cutlass::arch::cp_async_fence();
          gmem_wait();
          advance_smem_write_stage(iterator_A, iterator_B);
          advance_smem_read_stage();
          --gemm_k_iterations;
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_B.clear_mask(gemm_k_iterations == 0);
        }

        // The last warp-tile also converts the shared memory fragments used by
        // the first warp-tile of the next iteration
        if (warp_mma_k + 1 == Base::kWarpGemmIterations) {
          warp_mma_.transform(
              pipe_state.warp_transformed_frag_A_[(warp_mma_k + 1) % 2],
              pipe_state.warp_transformed_frag_B_[(warp_mma_k + 1) % 2],
              pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
              pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
        }
      }  // End of warp_mma_k loop

      // Apply scale ONCE after all warp MMAs in this K-block
      // OPTIMIZATION: Use explicit FMA instruction
      SafeInt32ToFloatConverter converter;
      FragmentC kblock_float = converter(kblock_int32_accum);

      CUTLASS_PRAGMA_UNROLL
      for (int el = 0; el < FragmentC::kElements; ++el) {
        accum[el] = __fmaf_rn(kblock_float[el], scale_factor, accum[el]);
      }
    } else {
      // =====================================================================
      // PER-TOKEN-GROUP SCALE MODE (OPTIMIZED V6)
      //
      // KEY OPTIMIZATIONS (based on NCU/PTX analysis vs Triton):
      //
      // 1. PRE-COMPUTED WARP POSITION: Move warp/lane computation outside
      //    the main loop using cached values (reduces ~30% integer ops)
      //
      // 2. DIRECT POINTER ARITHMETIC: Use raw pointer + offset instead of
      //    TensorRef::at() to eliminate repeated stride multiplication
      //
      // 3. EXPLICIT FMA: Use __fmaf_rn() to guarantee FMA instruction
      //    generation (avoids separate MUL+ADD)
      //
      // 4. MINIMAL SCALE ARRAY: Only 2 scales per thread (sf0, sf1) for
      //    kMmaTilesM=1 case, avoiding register pressure
      //
      // MMA 16x8x32 Fragment Layout (per thread):
      //   - Each thread owns 4 elements per MMA tile
      //   - Elements 0,1 correspond to row = quad (lane_idx / 4)
      //   - Elements 2,3 correspond to row = quad + 8
      // =====================================================================

      // Pre-compute warp position (constant for entire K-loop)
      const int warp_idx = threadIdx.x / 32;
      const int warp_idx_mn = warp_idx % (Shape::kM / InternalOperator::Shape::kM * 
                                          Shape::kN / InternalOperator::Shape::kN);
      const int warp_m = warp_idx_mn % (Shape::kM / InternalOperator::Shape::kM);
      const int warp_row_offset = warp_m * InternalOperator::Shape::kM;
      
      const int lane_idx = threadIdx.x % 32;
      const int quad = lane_idx / 4;  // 0-7, determines row within MMA tile

      static constexpr int kMmaTilesM = InternalOperator::Shape::kM / 16;
      static constexpr int kRowsPerTile = 8;
      
      // OPTIMIZATION: Pre-compute row indices (constant for this thread)
      // This eliminates repeated address calculation in the scale apply loop
      const int base_row = block_m_idx + warp_row_offset;
      
      // OPTIMIZATION: Direct pointer arithmetic instead of TensorRef::at()
      // scale_A layout: [M, K/group_size] in RowMajor, stride = K/group_size
      const ElementAccumC* scale_A_ptr = scale_A.data();
      const int scale_A_stride = scale_A.stride(0);
      
      // Load scales with pre-computed offsets (minimal integer ops)
      ElementAccumC scale_factors[kMmaTilesM * 2];
      
      CUTLASS_PRAGMA_UNROLL
      for (int tile_m = 0; tile_m < kMmaTilesM; ++tile_m) {
        const int row_0 = base_row + tile_m * 16 + quad;
        const int row_1 = row_0 + kRowsPerTile;
        
        // OPTIMIZATION: Direct pointer access with pre-computed offset
        // Eliminates: row * stride multiplication in TensorRef::at()
        const int offset_0 = row_0 * scale_A_stride + k_block_idx;
        const int offset_1 = row_1 * scale_A_stride + k_block_idx;
        
        const ElementAccumC scale_A_0 = scale_A_ptr[offset_0];
        const ElementAccumC scale_A_1 = scale_A_ptr[offset_1];
        
        // Pre-multiply with scale_B to avoid redundant multiplication
        scale_factors[tile_m * 2 + 0] = scale_A_0 * scale_B_val;
        scale_factors[tile_m * 2 + 1] = scale_A_1 * scale_B_val;
      }

      FragmentMmaC kblock_int32_accum;
      kblock_int32_accum.clear();

      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {
        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_A_;

        this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_B_;

        if (warp_mma_k > 0) {
          warp_mma_.transform(pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
              pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
              pipe_state.warp_loaded_frag_A_[warp_mma_k % 2],
              pipe_state.warp_loaded_frag_B_[warp_mma_k % 2]);
        }

        warp_mma_(kblock_int32_accum, 
                  pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
                  pipe_state.warp_transformed_frag_B_[warp_mma_k % 2], 
                  kblock_int32_accum);

        if (warp_mma_k < Base::kWarpGemmIterations - 1) {
          int group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
          int group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;
          copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                                 group_start_iteration_B);
        }

        if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
          int group_start_iteration_A = (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
          int group_start_iteration_B = (warp_mma_k + 1) * Detail::kAccessesPerGroupB;
          copy_tiles_and_advance(iterator_A, iterator_B, group_start_iteration_A,
                                 group_start_iteration_B);
          cutlass::arch::cp_async_fence();
          gmem_wait();
          advance_smem_write_stage(iterator_A, iterator_B);
          advance_smem_read_stage();
          --gemm_k_iterations;
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_B.clear_mask(gemm_k_iterations == 0);
        }

        if (warp_mma_k + 1 == Base::kWarpGemmIterations) {
          warp_mma_.transform(
              pipe_state.warp_transformed_frag_A_[(warp_mma_k + 1) % 2],
              pipe_state.warp_transformed_frag_B_[(warp_mma_k + 1) % 2],
              pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
              pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
        }
      }

      // =====================================================================
      // APPLY SCALE (OPTIMIZED - EXPLICIT FMA + NO INDEX COMPUTATION)
      //
      // Fragment layout per MMA tile (4 elements per thread):
      //   el 0,1 -> row group 0 -> scale_factors[tile_m * 2 + 0]
      //   el 2,3 -> row group 1 -> scale_factors[tile_m * 2 + 1]
      //
      // OPTIMIZATION: Use __fmaf_rn() to guarantee FMA instruction
      // This avoids potential register pressure from separate MUL+ADD
      // =====================================================================
      static constexpr int kElementsPerMmaTile = 4;
      static constexpr int kMmaTilesN = InternalOperator::Shape::kN / 8;
      
      CUTLASS_PRAGMA_UNROLL
      for (int tile_m = 0; tile_m < kMmaTilesM; ++tile_m) {
        const ElementAccumC sf0 = scale_factors[tile_m * 2 + 0];
        const ElementAccumC sf1 = scale_factors[tile_m * 2 + 1];
        
        CUTLASS_PRAGMA_UNROLL
        for (int tile_n = 0; tile_n < kMmaTilesN; ++tile_n) {
          // MMA tiles stored in column-major: tile_idx = tile_m + tile_n * kMmaTilesM
          const int tile_idx = tile_m + tile_n * kMmaTilesM;
          const int base_el = tile_idx * kElementsPerMmaTile;
          
          // OPTIMIZATION: Explicit FMA using __fmaf_rn intrinsic
          // This guarantees a single FMA instruction instead of MUL+ADD
          // accum = accum + int2float(mma_result) * scale
          accum[base_el + 0] = __fmaf_rn(__int2float_rn(kblock_int32_accum[base_el + 0]), sf0, accum[base_el + 0]);
          accum[base_el + 1] = __fmaf_rn(__int2float_rn(kblock_int32_accum[base_el + 1]), sf0, accum[base_el + 1]);
          accum[base_el + 2] = __fmaf_rn(__int2float_rn(kblock_int32_accum[base_el + 2]), sf1, accum[base_el + 2]);
          accum[base_el + 3] = __fmaf_rn(__int2float_rn(kblock_int32_accum[base_el + 3]), sf1, accum[base_el + 3]);
        }
      }
    }  // End of if constexpr (kIsPerTokenGroupScale)
  }

  /// Perform the specified number of threadblock mainloop iterations of matrix
  /// multiply-accumulate. Assumes prologue has been initiated.
  CUTLASS_DEVICE
  void gemm_iters(
      int gemm_k_iterations, ///< number of threadblock mainloop iterations
      FragmentC &accum,      ///< [in|out] accumulator tile (float)
      IteratorA &iterator_A, ///< [in|out] iterator over A operand in global memory
      IteratorB &iterator_B,
      cutlass::TensorRef<ElementScale, LayoutScale> scale_A, // blockwise scale tensor for A
      cutlass::TensorRef<ElementScale, LayoutScale> scale_B, // blockwise scale tensor for B
      int block_m_idx,
      int block_n_idx) ///< [in|out] iterator over B operand in global memory
  {
    PipeState pipe_state;

    // Disable global fetching if done with global fetch iterations
    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);

    // Load first warp-tile's A fragment from shared memory
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[0]);
    ++this->warp_tile_iterator_A_;

    // Load first warp-tile's B fragment from shared memory
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[0]);
    ++this->warp_tile_iterator_B_;

    // Transform, if necessary, the first warp-tile's shared memory fragments
    warp_mma_.transform(pipe_state.warp_transformed_frag_A_[0],
                        pipe_state.warp_transformed_frag_B_[0],
                        pipe_state.warp_loaded_frag_A_[0],
                        pipe_state.warp_loaded_frag_B_[0]);

    // Mainloop
    int k_iter_idx = 0;

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1); ++k_iter_idx) {
      mac_loop_iter(pipe_state, accum, iterator_A, iterator_B,
                    gemm_k_iterations, scale_A, scale_B, k_iter_idx,
                    block_m_idx, block_n_idx);
    }

    // Commit and drain all pending and predicated cp.async pnz from the GEMM mainloop
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }

  /// Perform a threadblock-scoped matrix multiply-accumulate
  CUTLASS_DEVICE
  void operator()(
      ///< problem size of GEMM
      int gemm_k_iterations,
      ///< destination accumulator tile (float)
      FragmentC &accum,
      ///< iterator over A operand in global memory
      IteratorA iterator_A,
      ///< iterator over B operand in global memory
      IteratorB iterator_B,
      ///< initial value of accumulator (float)
      FragmentC const &src_accum,
      cutlass::TensorRef<ElementScale, LayoutScale> scaleA,
      cutlass::TensorRef<ElementScale, LayoutScale> scaleB,
      ///< threadblock tile offset in M dimension (from kernel layer)
      int threadblock_tile_offset_m = -1,
      ///< threadblock tile offset in N dimension (from kernel layer)
      int threadblock_tile_offset_n = -1) {

    // Compute scale block indices from threadblock tile offsets
    // If offsets are not provided (legacy), fall back to blockIdx (incorrect for swizzled kernels)
    int tb_m = (threadblock_tile_offset_m >= 0) ? threadblock_tile_offset_m : blockIdx.x;
    int tb_n = (threadblock_tile_offset_n >= 0) ? threadblock_tile_offset_n : blockIdx.y;
    
    // Compute M index based on scale mode:
    // - Block-wise (kIsPerTokenGroupScale=false): block_m_idx = tile_m * Shape::kM / kScaleGranularityM
    // - Per-token-group (kIsPerTokenGroupScale=true): block_m_idx = tile_m * Shape::kM (base row index)
    int block_m_idx;
    if constexpr (kIsPerTokenGroupScale) {
      // Per-token-group mode: pass base row index (not block index)
      block_m_idx = tb_m * Shape::kM;
    } else {
      // Block-wise mode: pass block index
      block_m_idx = (tb_m * Shape::kM) / kScaleGranularityM;
    }

    // Column-wise block index for B – always block-wise
    int block_n_idx = (tb_n * Shape::kN) / kScaleGranularityN;

    // Prologue (start fetching iterations of global fragments into shared memory)
    prologue(iterator_A, iterator_B, gemm_k_iterations);

    // Wait until we have at least one completed global fetch stage
    gmem_wait();

    // Initialize destination accumulators with source accumulators
    accum = src_accum;

    // Perform the MAC-iterations with blockwise dequantization
    gemm_iters(gemm_k_iterations, accum, iterator_A, iterator_B, scaleA, scaleB,
               block_m_idx, block_n_idx);
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace threadblock
} // namespace gemm
} // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////
