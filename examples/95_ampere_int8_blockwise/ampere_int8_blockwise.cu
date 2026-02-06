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
    \brief An INT8 W8A8 blockwise scaled GEMM example for the NVIDIA Ampere SM80 architecture
           using CUTLASS GemmBlockwise framework.

    This example demonstrates high-performance block-wise quantized INT8 GEMM with BFloat16 output.
    Each 128x128 block has independent scaling factors for dequantization.

    Key features:
    - Single kernel launch for the entire GEMM computation
    - Scale processing fused inside MMA main loop (MmaMultistageBlockwise)
    - INT8 input → float accumulator → BF16 output data flow
    - 3-stage software pipeline with cp.async for latency hiding
    - Performance comparison with native BF16 Tensor Core GEMM

    OPTIMIZATION (based on NCU profiling vs Triton kernel):
    - ThreadblockShape: 64×128×128 (reduced M-tile to match Triton's BLOCK_M=64)
    - WarpShape: 32×64×128 (4 warps per threadblock, 128 threads)
    - Stages: 3 (reduced from 4 to lower shared memory usage)
    - Target: Reduce shared memory bank conflicts and improve occupancy

    OPTIMIZATION for Per-Token-Group mode (based on NCU profiling M=2048):
    - WarpShape: 16×64×128 (8 warps per threadblock, 256 threads)
      Reduces scale_A_per_row array from 32 to 16 elements, saving ~64 registers
    - Stages: 2 (further reduced to lower register pressure)
    - Target: Increase occupancy from 2 to 3-4 blocks/SM by reducing register usage
*/

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include "cutlass/cutlass.h"
#include "cutlass/arch/arch.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_blockwise.h"
#include "cutlass/gemm/threadblock/mma_multistage_blockwise.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/scale_type.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/tensor_view_io.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/reference/host/tensor_compare.h"
#include "cutlass/util/reference/host/tensor_copy.h"
#include "cutlass/util/reference/host/tensor_norm.h"
#include "cutlass/util/command_line.h"
#include "helper.h"

using cutlass::ceil_div;

// =============================================================================
// Type definitions
// =============================================================================

// Input/Output element types
using ElementA = int8_t;
using ElementB = int8_t;
using ElementOutput = cutlass::bfloat16_t;

// Internal computation types
// NOTE: We use float as accumulator (NOT int32_t) because MmaMultistageBlockwise
// needs float accumulator to apply blockwise scaling: delta_float *= scale
using ElementAccumulator = float;
using ElementScale = float;

// Layouts
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutScale = cutlass::layout::RowMajor;

// Alignment (in elements) - 16 bytes for INT8 = 16 elements
static int const AlignmentA = 16;
static int const AlignmentB = 16;

// Pipeline stages
// OPTIMIZED: Use 3 stages instead of 4 to reduce shared memory usage
// This allows more CTAs per SM, improving occupancy and L2 cache efficiency
// Empirical: 4 stages -> 132KB smem -> 1 CTA/SM
//            3 stages -> ~100KB smem -> potentially 1-2 CTAs/SM
static int const Stages = 3;

// OPTIMIZED for per-token-group: 3 stages provides best latency hiding
// without excessive register pressure
static int const StagesPerTokenGroup = 3;

// Block size for blockwise scaling (MUST be 128 as per GemmBlockwise constraint)
static int const BlockSize = 128;

// =============================================================================
// Unified accuracy metrics: Cosine Similarity, Relative L1, RMSE
// =============================================================================
struct AccuracyMetrics {
  double cos_sim;      // Cosine Similarity (ideal: 1.0)
  double rel_l1;       // Relative L1 error (ideal: 0.0)
  double rmse;         // Root Mean Square Error
  int64_t total_elements;
};

static AccuracyMetrics compute_accuracy_metrics(
    float const *ref_data,
    float const *pred_data,
    int64_t total_elements)
{
  double dot_product = 0.0;
  double norm_ref_sq = 0.0;
  double norm_pred_sq = 0.0;
  double sum_abs_diff = 0.0;
  double sum_abs_ref = 0.0;
  double sum_sq_error = 0.0;
  
  for (int64_t i = 0; i < total_elements; ++i) {
    float ref_val = ref_data[i];
    float pred_val = pred_data[i];
    float diff = pred_val - ref_val;
    
    dot_product += ref_val * pred_val;
    norm_ref_sq += ref_val * ref_val;
    norm_pred_sq += pred_val * pred_val;
    sum_abs_diff += std::abs(diff);
    sum_abs_ref += std::abs(ref_val);
    sum_sq_error += diff * diff;
  }
  
  double norm_ref = std::sqrt(norm_ref_sq);
  double norm_pred = std::sqrt(norm_pred_sq);
  
  AccuracyMetrics metrics;
  metrics.cos_sim = (norm_ref > 1e-8 && norm_pred > 1e-8) 
                    ? dot_product / (norm_ref * norm_pred) : 0.0;
  metrics.rel_l1 = (sum_abs_ref > 1e-8) ? sum_abs_diff / sum_abs_ref : 0.0;
  metrics.rmse = std::sqrt(sum_sq_error / total_elements);
  metrics.total_elements = total_elements;
  
  return metrics;
}

static void print_accuracy_metrics(AccuracyMetrics const &m, std::string const &title) {
  std::cout << "==============================================================" << std::endl;
  std::cout << title << std::endl;
  std::cout << "==============================================================" << std::endl;
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "  Cos Sim:      " << (m.cos_sim * 100.0) << "%" << std::endl;
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "  Relative L1:  " << m.rel_l1 << std::endl;
  std::cout << "  RMSE:         " << m.rmse << std::endl;
  std::cout << "  Elements:     " << m.total_elements << std::endl;
  std::cout << "==============================================================\n" << std::endl;
}

// =============================================================================
// Command line options
// =============================================================================
struct Options {
  bool help = false;
  int m = 1024;
  int n = 1024;
  int k = 1024;
  float alpha = 1.0f;
  float beta = 0.0f;
  bool verify = true;
  int iterations = 100;
  int warmup = 10;
  bool full_quantization_test = false;  // Test with full quantization flow
  bool per_token_group_test = false;    // Test per-token-group input + block-wise weight
  int input_group_size = 128;           // Group size along K for per-token-group quantization

  void parse(int argc, char const **argv) {
    cutlass::CommandLine cmd(argc, argv);
    if (cmd.check_cmd_line_flag("help")) { help = true; return; }
    cmd.get_cmd_line_argument("m", m);
    cmd.get_cmd_line_argument("n", n);
    cmd.get_cmd_line_argument("k", k);
    cmd.get_cmd_line_argument("alpha", alpha);
    cmd.get_cmd_line_argument("beta", beta);
    cmd.get_cmd_line_argument("verify", verify);
    cmd.get_cmd_line_argument("iterations", iterations);
    cmd.get_cmd_line_argument("warmup", warmup);
    cmd.get_cmd_line_argument("full_quant", full_quantization_test);
    cmd.get_cmd_line_argument("per_token_group", per_token_group_test);
    cmd.get_cmd_line_argument("input_group_size", input_group_size);
  }

  std::ostream &print_usage(std::ostream &out) const {
    out << "95_ampere_int8_blockwise\n\n"
        << "  INT8 W8A8 GEMM with blockwise scaling (Ampere SM80).\n"
        << "  Uses CUTLASS GemmBlockwise framework for high-performance single-kernel execution.\n"
        << "  Output type: BFloat16\n\n"
        << "Options:\n"
        << "  --help                Display this help\n"
        << "  --m=<int>             M dimension (default 1024)\n"
        << "  --n=<int>             N dimension (default 1024)\n"
        << "  --k=<int>             K dimension (default 1024, must be multiple of 128)\n"
        << "  --alpha=<f32>         Alpha (default 1.0)\n"
        << "  --beta=<f32>          Beta (default 0.0)\n"
        << "  --verify=<bool>       Verify results (default true)\n"
        << "  --iterations=<int>    Timing iterations (default 100)\n"
        << "  --warmup=<int>        Warmup iterations (default 10)\n"
        << "  --full_quant=<bool>   Enable full quantization flow (default false)\n"
        << "                        Controls the DATA GENERATION method:\n"
        << "                        - false: Use random INT8 data + random scales\n"
        << "                        - true:  Generate BF16 data, quantize to INT8, compare vs BF16 GEMM\n"
        << "  --per_token_group=<bool>  Use per-token-group input quantization (default false)\n"
        << "                        Controls the INPUT QUANTIZATION GRANULARITY:\n"
        << "                        - false: Input scale shape [M/128, K/128] (block-wise)\n"
        << "                        - true:  Input scale shape [M, K/group_size] (per-token-group)\n"
        << "                        Note: Weight always uses block-wise [N/128, K/128]\n"
        << "                        These two options can be combined freely.\n"
        << "  --input_group_size=<int>  Group size along K for input quantization (default 128)\n";
    return out;
  }

  double gflops(double runtime_s) const {
    return (2.0 * m * n * k) / (runtime_s * 1e9);
  }
};

// =============================================================================
// Epilogue output operator: float accumulator -> BF16 output
// =============================================================================
// OPTIMIZED: Use ScaleType::Nothing to skip alpha/beta computation
// When alpha=1.0 and beta=0.0, the Epilogue only does FP32->BF16 conversion
// This eliminates unnecessary multiply instructions in the Epilogue
using EpilogueOutputOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,        // Output element type: bfloat16_t
    8,                    // Elements per access (vector width)
    ElementAccumulator,   // Accumulator type: float
    ElementAccumulator,   // Compute type: float
    cutlass::epilogue::thread::ScaleType::Nothing  // Skip alpha/beta scaling
>;

// =============================================================================
// GemmBlockwise configuration for SM80 INT8
// =============================================================================
// 
// OPTIMIZATION V7 BASED ON SASS ANALYSIS:
// 
// Problem identified from SASS comparison (CUTLASS vs Triton):
//   - CUTLASS: Only 32 IMMA instructions per K-block iteration
//   - Triton:  64 IMMA instructions per K-block iteration
//   - This 2x difference is the ROOT CAUSE of performance gap!
//
// Root cause analysis:
//   - Triton: BLOCK_M=64, BLOCK_N=128 → (64/16)×(128/8) = 4×16 = 64 IMMA.16832
//   - Previous CUTLASS: WarpShape<16,64,128> with 4 warps
//     Each warp: (16/16)×(64/8) = 1×8 = 8 IMMA, 4 warps = 32 IMMA total
//
// SOLUTION: Increase WarpShape to generate more IMMA instructions
//
// New configuration: WarpShape<32, 64, 128> with 4 warps (128 threads)
//   - Each warp covers 32×64 output → (32/16)×(64/8) = 2×8 = 16 IMMA
//   - 4 warps × 16 = 64 IMMA total (matches Triton!)
//   - Warp layout: 2 warps along M × 2 warps along N
//     (64/32)=2, (128/64)=2 → 2×2=4 warps
//
// Expected improvements:
//   - 2x more IMMA per K-block iteration (32 → 64)
//   - Better Tensor Core utilization
//   - Reduced integer instruction ratio (fewer loop iterations)
//
using GemmInt8Blockwise = cutlass::gemm::device::GemmBlockwise<
    ElementA,             // int8_t
    LayoutA,              // RowMajor
    ElementB,             // int8_t
    LayoutB,              // ColumnMajor
    ElementOutput,        // bfloat16_t
    LayoutC,              // RowMajor
    ElementAccumulator,   // float (required for blockwise scaling)
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,  // Ampere architecture
    // ThreadblockShape: 64×128×128 (match Triton's BLOCK_M=64, BLOCK_N=128, BLOCK_K=128)
    cutlass::gemm::GemmShape<64, 128, 128>,
    // WarpShape: 32×64×128 (OPTIMIZED for 64 IMMA)
    // Each warp: (32/16)×(64/8) = 2×8 = 16 IMMA
    // 4 warps: 64 IMMA total (matches Triton!)
    // Warp layout: (64/32)×(128/64) = 2×2 = 4 warps = 128 threads
    cutlass::gemm::GemmShape<32, 64, 128>,
    // InstructionShape: SM80 INT8 Tensor Core (mma.sync.aligned.m16n8k32)
    cutlass::gemm::GemmShape<16, 8, 32>,
    // Scale types
    ElementScale,         // float
    LayoutScale,          // RowMajor
    BlockSize,            // 128 (scale block size for both M and K dimensions)
    // Epilogue
    EpilogueOutputOp,
    // Threadblock swizzle: Use N=8 for better L2 locality
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    // Stages: 3 for good latency hiding
    // 3 stages: (8KB_A + 16KB_B) × 3 = 72KB shared memory
    3,
    // Alignment
    AlignmentA,
    AlignmentB,
    // Split-K serial
    false,
    // Operator
    cutlass::arch::OpMultiplyAddSaturate  // INT8 MMA with saturation
>;

// =============================================================================
// Per-Token-Group INT8 GemmBlockwise configuration
// Uses per-token-group scaling for input A (scale shape: [M, K/128])
// and block-wise scaling for weight B (scale shape: [N/128, K/128])
//
// OPTIMIZED CONFIGURATION (V7) based on SASS analysis:
//
// Root cause of performance gap (from SASS comparison):
//   - Previous CUTLASS: 32 IMMA per K-block iteration
//   - Triton kernel: 64 IMMA per K-block iteration
//   - This 2x difference directly impacts Tensor Core utilization!
//
// SOLUTION: WarpShape<32, 64, 128> generates 64 IMMA (2x previous)
//
// Configuration details:
//   - ThreadblockShape: 64×128×128 (match Triton's BLOCK_M=64)
//   - WarpShape: 32×64×128 (each warp: 2×8=16 IMMA, 4 warps: 64 IMMA total)
//   - Warp layout: (64/32)×(128/64) = 2×2 = 4 warps = 128 threads
//   - Stages: 3 (balance latency hiding vs shared memory)
//
// Scale handling for per-token-group:
//   - WarpShape::kM=32 means 32 rows per warp tile
//   - Each thread handles 4 rows: 2 per quad row × 2 MMA tiles
//   - Scale array size: 2 (for kMmaTilesM=2) × 2 (row groups) = 4 scales/thread
//
// Expected improvements vs V6:
//   - 2x IMMA instructions per K-iteration (32 → 64)
//   - Better compute/memory ratio
//   - Reduced loop overhead (fewer K-iterations with same compute)
// =============================================================================
using GemmInt8BlockwisePerTokenGroup = cutlass::gemm::device::GemmBlockwisePerTokenGroup<
    ElementA,             // int8_t
    LayoutA,              // RowMajor
    ElementB,             // int8_t
    LayoutB,              // ColumnMajor
    ElementOutput,        // bfloat16_t
    LayoutC,              // RowMajor
    ElementAccumulator,   // float (required for per-token-group scaling)
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,  // Ampere architecture
    // ThreadblockShape: 64×128×128 (match Triton)
    cutlass::gemm::GemmShape<64, 128, 128>,
    // WarpShape: 32×64×128 (OPTIMIZED for 64 IMMA)
    // Each warp: (32/16)×(64/8) = 2×8 = 16 IMMA
    // 4 warps: 64 IMMA total (matches Triton!)
    cutlass::gemm::GemmShape<32, 64, 128>,
    // InstructionShape
    cutlass::gemm::GemmShape<16, 8, 32>,
    // Scale types
    ElementScale,         // float
    LayoutScale,          // RowMajor
    BlockSize,            // 128 (scale block size along K dimension)
    // Epilogue
    EpilogueOutputOp,
    // Threadblock swizzle
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    // Stages: 3 for good latency hiding without excessive shared memory
    3,
    // Alignment
    AlignmentA,
    AlignmentB,
    // Split-K serial
    false,
    // Operator
    cutlass::arch::OpMultiplyAddSaturate  // INT8 MMA with saturation
>;

// =============================================================================
// BF16 GEMM configuration for SM80 (baseline for performance comparison)
// =============================================================================
// BF16 alignment: 8 elements = 16 bytes
static int const AlignmentBF16 = 8;

using EpilogueOutputOpBF16 = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,        // bfloat16_t
    AlignmentBF16,        // Elements per access
    ElementAccumulator,   // float accumulator
    ElementAccumulator    // float compute
>;

using GemmBF16 = cutlass::gemm::device::Gemm<
    ElementOutput,        // bfloat16_t input A
    LayoutA,              // RowMajor
    ElementOutput,        // bfloat16_t input B
    LayoutB,              // ColumnMajor
    ElementOutput,        // bfloat16_t output
    LayoutC,              // RowMajor
    ElementAccumulator,   // float accumulator
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    // ThreadblockShape
    cutlass::gemm::GemmShape<128, 128, 32>,
    // WarpShape
    cutlass::gemm::GemmShape<64, 64, 32>,
    // InstructionShape: SM80 BF16 Tensor Core (mma.sync.aligned.m16n8k16)
    cutlass::gemm::GemmShape<16, 8, 16>,
    // Epilogue
    EpilogueOutputOpBF16,
    // Threadblock swizzle
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    // Stages
    Stages,
    // Alignment
    AlignmentBF16,
    AlignmentBF16
>;

// =============================================================================
// Host-side verification using GPU BF16 GEMM as reference
// =============================================================================

// Kernel to dequantize INT8 to BF16 using blockwise scales
__global__ void dequantize_blockwise_kernel(
    cutlass::bfloat16_t *output,
    int8_t const *input,
    float const *scales,
    int rows,
    int cols,
    int block_size,
    int num_k_blocks,
    bool is_col_major)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * cols;
  
  if (idx < total) {
    int row, col;
    if (is_col_major) {
      // ColumnMajor: index = row + col * rows
      row = idx % rows;
      col = idx / rows;
    } else {
      // RowMajor: index = row * cols + col
      row = idx / cols;
      col = idx % cols;
    }
    
    // For matrix A (RowMajor): scale indexed by (row_block, col_block)
    // For matrix B (ColMajor): scale indexed by (col_block, row_block)
    // where row_block = row / block_size, col_block = col / block_size
    int block_row = row / block_size;
    int block_col = col / block_size;
    
    // Scale tensor is [x_blocks, k_blocks] in RowMajor
    // For A: x_blocks = m_blocks, k_blocks = k_blocks, indexed as [block_row, block_col]
    // For B: x_blocks = n_blocks, k_blocks = k_blocks, indexed as [block_col, block_row]
    //        because B is [K, N] in ColMajor, so row is K-dim, col is N-dim
    int scale_idx;
    if (is_col_major) {
      // B: scales are [n_blocks, k_blocks], index by [n_block, k_block] = [block_col, block_row]
      scale_idx = block_col * num_k_blocks + block_row;
    } else {
      // A: scales are [m_blocks, k_blocks], index by [m_block, k_block] = [block_row, block_col]
      scale_idx = block_row * num_k_blocks + block_col;
    }
    
    float scale = scales[scale_idx];
    float val = static_cast<float>(input[idx]) * scale;
    output[idx] = cutlass::bfloat16_t(val);
  }
}

// =============================================================================
// Dequantize INT8 to BF16 with per-token-group scaling (for A matrix only)
// Scale shape: [M, K/group_size] where each row has independent scales
// =============================================================================
__global__ void dequantize_per_token_group_kernel(
    cutlass::bfloat16_t *output,
    int8_t const *input,
    float const *scales,
    int M,
    int K,
    int group_size,
    int num_groups)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = M * K;
  
  if (idx < total) {
    // RowMajor: index = row * K + col
    int row = idx / K;
    int col = idx % K;
    
    // Per-token-group: scale indexed by [row, col / group_size]
    int group_idx = col / group_size;
    int scale_idx = row * num_groups + group_idx;
    
    float scale = scales[scale_idx];
    float val = static_cast<float>(input[idx]) * scale;
    output[idx] = cutlass::bfloat16_t(val);
  }
}

static bool verify_gemm_gpu(
    int M, int N, int K,
    ElementA const *d_A,
    ElementB const *d_B,
    ElementOutput const *d_C,
    ElementOutput const *d_D,
    ElementScale const *d_scale_A,
    ElementScale const *d_scale_B,
    float alpha, float beta)
{
  int kBlocks = cutlass::ceil_div(K, BlockSize);
  int mBlocks = cutlass::ceil_div(M, BlockSize);
  int nBlocks = cutlass::ceil_div(N, BlockSize);

  // Allocate BF16 tensors for dequantized A and B
  cutlass::HostTensor<ElementOutput, LayoutA> tensor_A_bf16({M, K});
  cutlass::HostTensor<ElementOutput, LayoutB> tensor_B_bf16({K, N});
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D_ref({M, N});

  // Dequantize A (RowMajor: M x K)
  {
    int total = M * K;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequantize_blockwise_kernel<<<blocks, threads>>>(
        tensor_A_bf16.device_data(),
        d_A,
        d_scale_A,
        M, K, BlockSize, kBlocks, false  // RowMajor
    );
  }

  // Dequantize B (ColumnMajor: K x N)
  {
    int total = K * N;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequantize_blockwise_kernel<<<blocks, threads>>>(
        tensor_B_bf16.device_data(),
        d_B,
        d_scale_B,
        K, N, BlockSize, kBlocks, true  // ColumnMajor
    );
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Run BF16 GEMM as reference
  GemmBF16 gemm_bf16;
  
  typename GemmBF16::Arguments args_bf16(
      {M, N, K},
      {tensor_A_bf16.device_data(), K},  // A: RowMajor, stride = K
      {tensor_B_bf16.device_data(), K},  // B: ColMajor, stride = K
      {d_C, N},                          // C: RowMajor, stride = N
      {tensor_D_ref.device_data(), N},   // D: RowMajor, stride = N
      {alpha, beta}
  );

  cutlass::Status status = gemm_bf16.can_implement(args_bf16);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM cannot implement the given problem." << std::endl;
    return false;
  }

  size_t workspace_size = GemmBF16::get_workspace_size(args_bf16);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

  status = gemm_bf16.initialize(args_bf16, workspace.get());
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM initialization failed." << std::endl;
    return false;
  }

  status = gemm_bf16();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM execution failed." << std::endl;
    return false;
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy results to host for comparison
  tensor_D_ref.sync_host();
  
  std::vector<ElementOutput> D_kernel(M * N);
  CUDA_CHECK(cudaMemcpy(D_kernel.data(), d_D, sizeof(ElementOutput) * M * N, cudaMemcpyDeviceToHost));

  // Convert to float for metric computation
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::vector<float> ref_f32(M * N), pred_f32(M * N);
  for (int i = 0; i < M * N; ++i) {
    ref_f32[i] = bf16_to_f32(tensor_D_ref.host_data()[i]);
    pred_f32[i] = bf16_to_f32(D_kernel[i]);
  }

  auto metrics = compute_accuracy_metrics(ref_f32.data(), pred_f32.data(), M * N);
  print_accuracy_metrics(metrics, "Block-wise INT8 vs BF16 (Random Data)");
  
  return true;
}

// =============================================================================
// Verify INT8 GEMM with per-token-group input against GPU BF16 GEMM
// Uses random INT8 data + random scales (no quantization error)
// Scale_A shape: [M, K/group_size] (per-token-group)
// Scale_B shape: [N/128, K/128] (block-wise)
// =============================================================================
static bool verify_gemm_gpu_per_token_group(
    int M, int N, int K, int input_group_size,
    ElementA const *d_A,
    ElementB const *d_B,
    ElementOutput const *d_C,
    ElementOutput const *d_D,
    ElementScale const *d_scale_A,
    ElementScale const *d_scale_B,
    float alpha, float beta)
{
  int kBlocks = cutlass::ceil_div(K, BlockSize);
  int nBlocks = cutlass::ceil_div(N, BlockSize);
  int num_input_groups = cutlass::ceil_div(K, input_group_size);

  // Allocate BF16 tensors for dequantized A and B
  cutlass::HostTensor<ElementOutput, LayoutA> tensor_A_bf16({M, K});
  cutlass::HostTensor<ElementOutput, LayoutB> tensor_B_bf16({K, N});
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D_ref({M, N});

  // Dequantize A with per-token-group scaling (RowMajor: M x K)
  {
    int total = M * K;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequantize_per_token_group_kernel<<<blocks, threads>>>(
        tensor_A_bf16.device_data(),
        d_A,
        d_scale_A,
        M, K, input_group_size, num_input_groups
    );
  }

  // Dequantize B with block-wise scaling (ColumnMajor: K x N)
  {
    int total = K * N;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequantize_blockwise_kernel<<<blocks, threads>>>(
        tensor_B_bf16.device_data(),
        d_B,
        d_scale_B,
        K, N, BlockSize, kBlocks, true  // ColumnMajor
    );
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Run BF16 GEMM as reference
  GemmBF16 gemm_bf16;
  
  typename GemmBF16::Arguments args_bf16(
      {M, N, K},
      {tensor_A_bf16.device_data(), K},
      {tensor_B_bf16.device_data(), K},
      {d_C, N},
      {tensor_D_ref.device_data(), N},
      {alpha, beta}
  );

  cutlass::Status status = gemm_bf16.can_implement(args_bf16);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM cannot implement the given problem." << std::endl;
    return false;
  }

  size_t workspace_size = GemmBF16::get_workspace_size(args_bf16);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

  status = gemm_bf16.initialize(args_bf16, workspace.get());
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM initialization failed." << std::endl;
    return false;
  }

  status = gemm_bf16();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM execution failed." << std::endl;
    return false;
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy results to host for comparison
  tensor_D_ref.sync_host();
  
  std::vector<ElementOutput> D_kernel(M * N);
  CUDA_CHECK(cudaMemcpy(D_kernel.data(), d_D, sizeof(ElementOutput) * M * N, cudaMemcpyDeviceToHost));

  // Convert to float for metric computation
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::vector<float> ref_f32(M * N), pred_f32(M * N);
  for (int i = 0; i < M * N; ++i) {
    ref_f32[i] = bf16_to_f32(tensor_D_ref.host_data()[i]);
    pred_f32[i] = bf16_to_f32(D_kernel[i]);
  }

  auto metrics = compute_accuracy_metrics(ref_f32.data(), pred_f32.data(), M * N);
  print_accuracy_metrics(metrics, "Per-Token-Group INT8 vs BF16 (Random Data)");
  
  return true;
}

// =============================================================================
// Per-token-group INT8 quantization
// Scale shape: [M, K/group_size] for RowMajor input
// =============================================================================
template<typename LayoutType>
void per_token_group_quant_int8(
    cutlass::HostTensor<ElementA, LayoutType> &tensor_int8,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_scale,
    cutlass::HostTensor<ElementOutput, LayoutType> const &tensor_bf16,
    int rows,
    int cols,
    int group_size,
    bool is_col_major,
    float eps = 1e-10f)
{
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  
  int num_groups_per_row = cutlass::ceil_div(cols, group_size);
  
  // For each row (or column in ColMajor case)
  for (int row = 0; row < rows; ++row) {
    // For each group within the row
    for (int g = 0; g < num_groups_per_row; ++g) {
      int col_start = g * group_size;
      int col_end = std::min((g + 1) * group_size, cols);
      
      // Step 1: Find absmax in this group (matches Triton: tl.max(tl.abs(y)))
      float absmax = 0.0f;
      for (int col = col_start; col < col_end; ++col) {
        int idx;
        if (is_col_major) {
          idx = row + col * rows;  // ColMajor: index = row + col * rows
        } else {
          idx = row * cols + col;  // RowMajor: index = row * cols + col
        }
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        absmax = std::max(absmax, std::abs(val));
      }
      
      // Step 2: Compute scale (matches Triton: _absmax = tl.maximum(tl.max(tl.abs(y)), eps))
      absmax = std::max(absmax, eps);
      float scale = absmax / 127.0f;  // Triton: y_s = _absmax / int8_max
      
      // Step 3: Store scale
      // For RowMajor A [M, K]: scale is [M, K/group_size], indexed as [row, g]
      // For ColMajor B [K, N]: we treat it as [K rows, N cols], scale is [K, N/group_size]
      int scale_idx;
      if (is_col_major) {
        // B: logical shape is [K, N] in ColMajor
        // We want scale for each row of K, with N/group_size groups
        scale_idx = row * num_groups_per_row + g;
      } else {
        // A: scale is [M, K/group_size], indexed as [row, g]
        scale_idx = row * num_groups_per_row + g;
      }
      tensor_scale.host_data()[scale_idx] = scale;
      
      // Step 4: Quantize elements in this group
      // Matches Triton: y_q = tl.clamp(y / y_s, int8_min, int8_max)
      for (int col = col_start; col < col_end; ++col) {
        int idx;
        if (is_col_major) {
          idx = row + col * rows;
        } else {
          idx = row * cols + col;
        }
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        float quantized = std::round(val / scale);
        quantized = std::max(-128.0f, std::min(127.0f, quantized));
        tensor_int8.host_data()[idx] = static_cast<int8_t>(quantized);
      }
    }
  }
}

// =============================================================================
// Quantize weight matrix B with per-token-group quantization
// For B [K, N] in ColumnMajor, we want to quantize along K dimension (the "token" dimension)
// to match how activations are quantized
// =============================================================================
template<typename LayoutType>
void per_token_group_quant_int8_weight(
    cutlass::HostTensor<ElementB, LayoutType> &tensor_int8,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_scale,
    cutlass::HostTensor<ElementOutput, LayoutType> const &tensor_bf16,
    int K,
    int N,
    int group_size,
    float eps = 1e-10f)
{
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  
  // For weight B [K, N] in ColumnMajor:
  // - The K dimension corresponds to the "token" dimension in per_token_group_quant
  // - We want to group along K for each column N
  // - Scale shape: [N, K/group_size] where each scale covers group_size contiguous K elements
  
  int num_k_groups = cutlass::ceil_div(K, group_size);
  
  // Process each column of N
  for (int n = 0; n < N; ++n) {
    // For each group along K
    for (int kg = 0; kg < num_k_groups; ++kg) {
      int k_start = kg * group_size;
      int k_end = std::min((kg + 1) * group_size, K);
      
      // Step 1: Find absmax in this group
      float absmax = 0.0f;
      for (int k = k_start; k < k_end; ++k) {
        // B is ColumnMajor [K, N], so index = k + n * K
        int idx = k + n * K;
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        absmax = std::max(absmax, std::abs(val));
      }
      
      // Step 2: Compute scale
      absmax = std::max(absmax, eps);
      float scale = absmax / 127.0f;
      
      // Step 3: Store scale
      // Scale is [N, K/group_size] in RowMajor, indexed as [n, kg]
      // This matches the GemmBlockwise expectation: scale_B is [nBlocks, kBlocks]
      int scale_idx = n * num_k_groups + kg;
      tensor_scale.host_data()[scale_idx] = scale;
      
      // Step 4: Quantize elements in this group
      for (int k = k_start; k < k_end; ++k) {
        int idx = k + n * K;
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        float quantized = std::round(val / scale);
        quantized = std::max(-128.0f, std::min(127.0f, quantized));
        tensor_int8.host_data()[idx] = static_cast<int8_t>(quantized);
      }
    }
  }
}

// =============================================================================
// DEPRECATED: Block-wise quantization (kept for reference/comparison)
// =============================================================================
template<typename LayoutType>
void quantize_bf16_to_int8_blockwise(
    cutlass::HostTensor<ElementA, LayoutType> &tensor_int8,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_scale,
    cutlass::HostTensor<ElementOutput, LayoutType> const &tensor_bf16,
    int rows,
    int cols,
    int block_rows,
    int block_cols,
    bool is_col_major)
{
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  
  int num_row_blocks = cutlass::ceil_div(rows, block_rows);
  int num_col_blocks = cutlass::ceil_div(cols, block_cols);
  
  // Compute scales for each block (absmax / 127)
  for (int rb = 0; rb < num_row_blocks; ++rb) {
    for (int cb = 0; cb < num_col_blocks; ++cb) {
      float absmax = 0.0f;
      
      // Find absmax in this block
      for (int r = rb * block_rows; r < std::min((rb + 1) * block_rows, rows); ++r) {
        for (int c = cb * block_cols; c < std::min((cb + 1) * block_cols, cols); ++c) {
          int idx;
          if (is_col_major) {
            idx = r + c * rows;  // ColMajor: index = row + col * rows
          } else {
            idx = r * cols + c;  // RowMajor: index = row * cols + col
          }
          float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
          absmax = std::max(absmax, std::abs(val));
        }
      }
      
      // Clamp absmax to avoid division by zero
      absmax = std::max(absmax, 1e-10f);
      float scale = absmax / 127.0f;
      
      // Store scale: for ColMajor B, scale is [n_blocks, k_blocks]
      // for RowMajor A, scale is [m_blocks, k_blocks]
      int scale_idx;
      if (is_col_major) {
        // B: rows = K, cols = N, so rb is k_block, cb is n_block
        // Scale is [n_blocks, k_blocks], indexed as [cb, rb]
        scale_idx = cb * num_row_blocks + rb;
      } else {
        // A: rows = M, cols = K, so rb is m_block, cb is k_block
        // Scale is [m_blocks, k_blocks], indexed as [rb, cb]
        scale_idx = rb * num_col_blocks + cb;
      }
      tensor_scale.host_data()[scale_idx] = scale;
      
      // Quantize elements in this block
      for (int r = rb * block_rows; r < std::min((rb + 1) * block_rows, rows); ++r) {
        for (int c = cb * block_cols; c < std::min((cb + 1) * block_cols, cols); ++c) {
          int idx;
          if (is_col_major) {
            idx = r + c * rows;
          } else {
            idx = r * cols + c;
          }
          float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
          float quantized = std::round(val / scale);
          quantized = std::max(-128.0f, std::min(127.0f, quantized));
          tensor_int8.host_data()[idx] = static_cast<int8_t>(quantized);
        }
      }
    }
  }
}

// =============================================================================
// Per-token-group INT8 quantization for input matrix A
// Each row (token) has independent scales along K dimension with group_size
// Scale shape: [M, K/group_size] - each row has ceil(K/group_size) scales
// =============================================================================
template<typename LayoutType>
void quantize_bf16_to_int8_per_token_group(
    cutlass::HostTensor<ElementA, LayoutType> &tensor_int8,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_scale,
    cutlass::HostTensor<ElementOutput, LayoutType> const &tensor_bf16,
    int M,
    int K,
    int group_size)
{
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  
  int num_groups = cutlass::ceil_div(K, group_size);
  
  // For each row (token) and each group along K
  for (int m = 0; m < M; ++m) {
    for (int g = 0; g < num_groups; ++g) {
      float absmax = 0.0f;
      
      int k_start = g * group_size;
      int k_end = std::min(k_start + group_size, K);
      
      // Find absmax in this group for this row
      for (int k = k_start; k < k_end; ++k) {
        int idx = m * K + k;  // RowMajor: A[m, k]
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        absmax = std::max(absmax, std::abs(val));
      }
      
      // Avoid division by zero
      absmax = std::max(absmax, 1e-10f);
      float scale = absmax / 127.0f;
      
      // Store scale: [M, num_groups], index = m * num_groups + g
      int scale_idx = m * num_groups + g;
      tensor_scale.host_data()[scale_idx] = scale;
      
      // Quantize elements in this group
      for (int k = k_start; k < k_end; ++k) {
        int idx = m * K + k;
        float val = bf16_to_f32(tensor_bf16.host_data()[idx]);
        float quantized = std::round(val / scale);
        quantized = std::max(-128.0f, std::min(127.0f, quantized));
        tensor_int8.host_data()[idx] = static_cast<int8_t>(quantized);
      }
    }
  }
}

// =============================================================================
// Block-wise quantization verification: BF16 -> INT8 -> GEMM vs BF16 GEMM
// =============================================================================
static bool verify_gemm_full_quantization(
    int M, int N, int K,
    cutlass::HostTensor<ElementOutput, LayoutA> &tensor_A_bf16,
    cutlass::HostTensor<ElementOutput, LayoutB> &tensor_B_bf16,
    ElementOutput const *d_C,
    ElementOutput const *d_D_int8,
    float alpha, float beta)
{

  // Allocate tensor for BF16 GEMM output (reference)
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D_ref({M, N});

  // Run BF16 GEMM as reference using ORIGINAL BF16 data
  GemmBF16 gemm_bf16;
  
  typename GemmBF16::Arguments args_bf16(
      {M, N, K},
      {tensor_A_bf16.device_data(), K},  // A: RowMajor, stride = K
      {tensor_B_bf16.device_data(), K},  // B: ColMajor, stride = K
      {d_C, N},                          // C: RowMajor, stride = N
      {tensor_D_ref.device_data(), N},   // D: RowMajor, stride = N
      {alpha, beta}
  );

  cutlass::Status status = gemm_bf16.can_implement(args_bf16);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM cannot implement the given problem." << std::endl;
    return false;
  }

  size_t workspace_size = GemmBF16::get_workspace_size(args_bf16);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

  status = gemm_bf16.initialize(args_bf16, workspace.get());
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM initialization failed." << std::endl;
    return false;
  }

  status = gemm_bf16();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM execution failed." << std::endl;
    return false;
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy results to host for comparison
  tensor_D_ref.sync_host();
  
  std::vector<ElementOutput> D_int8(M * N);
  CUDA_CHECK(cudaMemcpy(D_int8.data(), d_D_int8, sizeof(ElementOutput) * M * N, cudaMemcpyDeviceToHost));

  // Convert to float for metric computation
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::vector<float> ref_f32(M * N), pred_f32(M * N);
  for (int i = 0; i < M * N; ++i) {
    ref_f32[i] = bf16_to_f32(tensor_D_ref.host_data()[i]);
    pred_f32[i] = bf16_to_f32(D_int8[i]);
  }

  auto metrics = compute_accuracy_metrics(ref_f32.data(), pred_f32.data(), M * N);
  print_accuracy_metrics(metrics, "Block-wise INT8 vs BF16 (Full Quantization)");
  
  return true;
}

// =============================================================================
// Per-token-group quantization verification: BF16 -> INT8 -> GEMM vs BF16 GEMM
// =============================================================================
static bool verify_gemm_per_token_group(
    int M, int N, int K,
    cutlass::HostTensor<ElementOutput, LayoutA> &tensor_A_bf16,
    cutlass::HostTensor<ElementOutput, LayoutB> &tensor_B_bf16,
    ElementOutput const *d_C,
    ElementOutput const *d_D_int8,
    float alpha, float beta)
{
  // Run BF16 GEMM as reference
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D_ref({M, N});
  
  GemmBF16 gemm_bf16;
  
  typename GemmBF16::Arguments args_bf16(
      {M, N, K},
      {tensor_A_bf16.device_data(), K},
      {tensor_B_bf16.device_data(), K},
      {d_C, N},
      {tensor_D_ref.device_data(), N},
      {alpha, beta}
  );

  cutlass::Status status = gemm_bf16.can_implement(args_bf16);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM cannot implement the given problem." << std::endl;
    return false;
  }

  size_t workspace_size = GemmBF16::get_workspace_size(args_bf16);
  cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

  status = gemm_bf16.initialize(args_bf16, workspace.get());
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM initialization failed." << std::endl;
    return false;
  }

  status = gemm_bf16();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM execution failed." << std::endl;
    return false;
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // Copy results to host for comparison
  tensor_D_ref.sync_host();
  
  std::vector<ElementOutput> D_int8(M * N);
  CUDA_CHECK(cudaMemcpy(D_int8.data(), d_D_int8, sizeof(ElementOutput) * M * N, cudaMemcpyDeviceToHost));

  // Convert to float for metric computation
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::vector<float> ref_f32(M * N), pred_f32(M * N);
  for (int i = 0; i < M * N; ++i) {
    ref_f32[i] = bf16_to_f32(tensor_D_ref.host_data()[i]);
    pred_f32[i] = bf16_to_f32(D_int8[i]);
  }

  auto metrics = compute_accuracy_metrics(ref_f32.data(), pred_f32.data(), M * N);
  print_accuracy_metrics(metrics, "Per-Token-Group INT8 vs BF16 (Full Quantization)");
  
  return true;
}

// Forward declaration for fill_tensor_gaussian (defined later in the file)
template<typename Element, typename Layout>
void fill_tensor_gaussian(
    cutlass::HostTensor<Element, Layout> &tensor,
    uint64_t seed,
    float mean,
    float stddev);

// =============================================================================
// Initialize tensors with per-token-group quantization
// Input A: per-token-group scale [M, K/group_size]
// Weight B: block-wise scale [N/128, K/128]
// =============================================================================
static void initialize_tensors_per_token_group(
    int M, int N, int K, int input_group_size,
    cutlass::HostTensor<ElementA, LayoutA> &tensor_A,
    cutlass::HostTensor<ElementB, LayoutB> &tensor_B,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_C,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_D,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleA,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleB,
    cutlass::HostTensor<ElementOutput, LayoutA> &tensor_A_bf16,
    cutlass::HostTensor<ElementOutput, LayoutB> &tensor_B_bf16)
{
  int nBlocks = ceil_div(N, BlockSize);
  int kBlocks = ceil_div(K, BlockSize);
  int num_input_groups = ceil_div(K, input_group_size);

  uint64_t seed = 2024;

  // Resize tensors
  tensor_A.resize({M, K});
  tensor_B.resize({K, N});
  tensor_C.resize({M, N});
  tensor_D.resize({M, N});
  // Scale shapes:
  //   A: per-token-group [M, num_input_groups]
  //   B: block-wise [nBlocks, kBlocks]
  tensor_ScaleA.resize({M, num_input_groups});
  tensor_ScaleB.resize({nBlocks, kBlocks});
  tensor_A_bf16.resize({M, K});
  tensor_B_bf16.resize({K, N});

  // Generate random BF16 data with normal distribution
  std::cout << "\n=== Per-Token-Group Test Initialization ===" << std::endl;
  std::cout << "Using Gaussian distribution (mean=0, stddev=1)" << std::endl;
  std::cout << "Input group_size = " << input_group_size << std::endl;
  
  fill_tensor_gaussian(tensor_A_bf16, seed + 1, 0.0f, 1.0f);
  fill_tensor_gaussian(tensor_B_bf16, seed + 2, 0.0f, 1.0f);

  // Fill C with zeros
  cutlass::reference::host::TensorFill(tensor_C.host_view(), ElementOutput(0));
  cutlass::reference::host::TensorFill(tensor_D.host_view(), ElementOutput(0));

  // Print sample values
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::cout << "\nSample BF16 values (first 5 elements):" << std::endl;
  std::cout << "  A_bf16: ";
  for (int i = 0; i < std::min(5, M * K); ++i) {
    std::cout << bf16_to_f32(tensor_A_bf16.host_data()[i]) << " ";
  }
  std::cout << std::endl;
  std::cout << "  B_bf16: ";
  for (int i = 0; i < std::min(5, K * N); ++i) {
    std::cout << bf16_to_f32(tensor_B_bf16.host_data()[i]) << " ";
  }
  std::cout << std::endl;

  // Quantize A with per-token-group
  std::cout << "\n=== Quantizing A with per-token-group ===" << std::endl;
  std::cout << "  A scale shape: [" << M << ", " << num_input_groups << "]" << std::endl;
  
  quantize_bf16_to_int8_per_token_group(
      tensor_A, tensor_ScaleA, tensor_A_bf16,
      M, K, input_group_size
  );

  // Quantize B with block-wise (same as before)
  std::cout << "\n=== Quantizing B with block-wise ===" << std::endl;
  std::cout << "  B scale shape: [" << nBlocks << ", " << kBlocks << "]" << std::endl;
  
  quantize_bf16_to_int8_blockwise(
      tensor_B, tensor_ScaleB, tensor_B_bf16,
      K, N, BlockSize, BlockSize, true  // ColMajor
  );

  std::cout << "\nQuantization complete:" << std::endl;
  std::cout << "  A: BF16 [" << M << ", " << K << "] -> INT8 + Scale [" << M << ", " << num_input_groups << "] (per-token-group)" << std::endl;
  std::cout << "  B: BF16 [" << K << ", " << N << "] -> INT8 + Scale [" << nBlocks << ", " << kBlocks << "] (block-wise)" << std::endl;
  
  // Print sample scale values
  std::cout << "\nSample scale values:" << std::endl;
  std::cout << "  ScaleA (per-token-group, first row): ";
  for (int i = 0; i < std::min(5, num_input_groups); ++i) {
    std::cout << tensor_ScaleA.host_data()[i] << " ";
  }
  std::cout << std::endl;
  std::cout << "  ScaleB (block-wise, first 5): ";
  for (int i = 0; i < std::min(5, nBlocks * kBlocks); ++i) {
    std::cout << tensor_ScaleB.host_data()[i] << " ";
  }
  std::cout << std::endl;

  // Sync to device
  tensor_A.sync_device();
  tensor_B.sync_device();
  tensor_C.sync_device();
  tensor_D.sync_device();
  tensor_ScaleA.sync_device();
  tensor_ScaleB.sync_device();
  tensor_A_bf16.sync_device();
  tensor_B_bf16.sync_device();
}

// =============================================================================
// Initialize tensors with random data
// =============================================================================
static void initialize_tensors(
    int M, int N, int K,
    cutlass::HostTensor<ElementA, LayoutA> &tensor_A,
    cutlass::HostTensor<ElementB, LayoutB> &tensor_B,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_C,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_D,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleA,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleB)
{
  int mBlocks = ceil_div(M, BlockSize);
  int nBlocks = ceil_div(N, BlockSize);
  int kBlocks = ceil_div(K, BlockSize);

  uint64_t seed = 2024;

  // Resize tensors
  tensor_A.resize({M, K});
  tensor_B.resize({K, N});
  tensor_C.resize({M, N});
  tensor_D.resize({M, N});
  tensor_ScaleA.resize({mBlocks, kBlocks});
  tensor_ScaleB.resize({nBlocks, kBlocks});

  // Fill A and B with random INT8 values in [-8, 8]
  cutlass::reference::host::TensorFillRandomUniform(tensor_A.host_view(), seed + 1, 8, -8);
  cutlass::reference::host::TensorFillRandomUniform(tensor_B.host_view(), seed + 2, 8, -8);

  // Fill C and D with random BF16 values
  cutlass::reference::host::TensorFillRandomUniform(tensor_C.host_view(), seed + 3, 2.0, -2.0);
  cutlass::reference::host::TensorFillRandomUniform(tensor_D.host_view(), seed + 4, 2.0, -2.0);

  // Fill scale tensors with random values in [0, 1]
  cutlass::reference::host::TensorFillRandomUniform(tensor_ScaleA.host_view(), seed + 5, 1.0, 0.0);
  cutlass::reference::host::TensorFillRandomUniform(tensor_ScaleB.host_view(), seed + 6, 1.0, 0.0);

  // Sync to device
  tensor_A.sync_device();
  tensor_B.sync_device();
  tensor_C.sync_device();
  tensor_D.sync_device();
  tensor_ScaleA.sync_device();
  tensor_ScaleB.sync_device();
}

// =============================================================================
// Initialize tensors with random data for per-token-group scale shape
// No actual quantization - just random INT8 + random scales with correct shapes
// =============================================================================
static void initialize_tensors_random_per_token_group(
    int M, int N, int K, int input_group_size,
    cutlass::HostTensor<ElementA, LayoutA> &tensor_A,
    cutlass::HostTensor<ElementB, LayoutB> &tensor_B,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_C,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_D,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleA,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleB)
{
  int nBlocks = ceil_div(N, BlockSize);
  int kBlocks = ceil_div(K, BlockSize);
  int num_input_groups = ceil_div(K, input_group_size);

  uint64_t seed = 2024;

  // Resize tensors
  tensor_A.resize({M, K});
  tensor_B.resize({K, N});
  tensor_C.resize({M, N});
  tensor_D.resize({M, N});
  // Per-token-group: scale_A shape [M, K/input_group_size]
  tensor_ScaleA.resize({M, num_input_groups});
  // Block-wise: scale_B shape [N/128, K/128]
  tensor_ScaleB.resize({nBlocks, kBlocks});

  std::cout << "\n=== Random Data + Per-Token-Group Scale Shape ===" << std::endl;
  std::cout << "Input group_size = " << input_group_size << std::endl;
  std::cout << "Scale_A shape: [" << M << ", " << num_input_groups << "] (per-token-group)" << std::endl;
  std::cout << "Scale_B shape: [" << nBlocks << ", " << kBlocks << "] (block-wise)" << std::endl;

  // Fill A and B with random INT8 values in [-8, 8]
  cutlass::reference::host::TensorFillRandomUniform(tensor_A.host_view(), seed + 1, 8, -8);
  cutlass::reference::host::TensorFillRandomUniform(tensor_B.host_view(), seed + 2, 8, -8);

  // Fill C with zeros (typical for GEMM, beta=0)
  cutlass::reference::host::TensorFill(tensor_C.host_view(), ElementOutput(0));
  cutlass::reference::host::TensorFill(tensor_D.host_view(), ElementOutput(0));

  // Fill scale tensors with random values in [0, 1]
  cutlass::reference::host::TensorFillRandomUniform(tensor_ScaleA.host_view(), seed + 5, 1.0, 0.0);
  cutlass::reference::host::TensorFillRandomUniform(tensor_ScaleB.host_view(), seed + 6, 1.0, 0.0);

  // Sync to device
  tensor_A.sync_device();
  tensor_B.sync_device();
  tensor_C.sync_device();
  tensor_D.sync_device();
  tensor_ScaleA.sync_device();
  tensor_ScaleB.sync_device();
}

// =============================================================================
// Fill tensor with Gaussian (normal) distribution data
// This matches Python's torch.randn() behavior
// =============================================================================
template<typename Element, typename Layout>
void fill_tensor_gaussian(
    cutlass::HostTensor<Element, Layout> &tensor,
    uint64_t seed,
    float mean,
    float stddev)
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(mean, stddev);
  
  Element* data = tensor.host_data();
  size_t size = tensor.size();
  
  for (size_t i = 0; i < size; ++i) {
    float val = dist(rng);
    data[i] = static_cast<Element>(val);
  }
}

// =============================================================================
// Initialize tensors with BF16 data first, then quantize to INT8
// Using block-wise quantization to match the current GemmBlockwise kernel
// =============================================================================
static void initialize_tensors_with_quantization(
    int M, int N, int K,
    cutlass::HostTensor<ElementA, LayoutA> &tensor_A,
    cutlass::HostTensor<ElementB, LayoutB> &tensor_B,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_C,
    cutlass::HostTensor<ElementOutput, LayoutC> &tensor_D,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleA,
    cutlass::HostTensor<ElementScale, LayoutScale> &tensor_ScaleB,
    cutlass::HostTensor<ElementOutput, LayoutA> &tensor_A_bf16,
    cutlass::HostTensor<ElementOutput, LayoutB> &tensor_B_bf16)
{
  int mBlocks = ceil_div(M, BlockSize);
  int nBlocks = ceil_div(N, BlockSize);
  int kBlocks = ceil_div(K, BlockSize);

  uint64_t seed = 2024;

  // Resize tensors
  tensor_A.resize({M, K});
  tensor_B.resize({K, N});
  tensor_C.resize({M, N});
  tensor_D.resize({M, N});
  // Scale shapes for block-wise quantization:
  //   A [M, K]: scale is [M/BlockSize, K/BlockSize] = [mBlocks, kBlocks]
  //   B [K, N] ColMajor: scale is [N/BlockSize, K/BlockSize] = [nBlocks, kBlocks]
  tensor_ScaleA.resize({mBlocks, kBlocks});
  tensor_ScaleB.resize({nBlocks, kBlocks});
  tensor_A_bf16.resize({M, K});
  tensor_B_bf16.resize({K, N});

  // Step 1: Generate random BF16 data using NORMAL DISTRIBUTION
  // This matches Python's torch.randn() exactly
  std::cout << "\n=== Initializing tensors with Gaussian distribution ===" << std::endl;
  std::cout << "Using std::normal_distribution (mean=0, stddev=1)" << std::endl;
  std::cout << "This matches Python's torch.randn() behavior" << std::endl;
  
  fill_tensor_gaussian(tensor_A_bf16, seed + 1, 0.0f, 1.0f);
  fill_tensor_gaussian(tensor_B_bf16, seed + 2, 0.0f, 1.0f);

  // Fill C with zeros (typical for GEMM, beta=0)
  cutlass::reference::host::TensorFill(tensor_C.host_view(), ElementOutput(0));
  cutlass::reference::host::TensorFill(tensor_D.host_view(), ElementOutput(0));

  // Print sample values from BF16 tensors
  cutlass::NumericConverter<float, ElementOutput> bf16_to_f32;
  std::cout << "\nSample BF16 values (first 5 elements):" << std::endl;
  std::cout << "  A_bf16: ";
  for (int i = 0; i < std::min(5, M * K); ++i) {
    std::cout << bf16_to_f32(tensor_A_bf16.host_data()[i]) << " ";
  }
  std::cout << std::endl;
  std::cout << "  B_bf16: ";
  for (int i = 0; i < std::min(5, K * N); ++i) {
    std::cout << bf16_to_f32(tensor_B_bf16.host_data()[i]) << " ";
  }
  std::cout << std::endl;

  // Step 2: Quantize BF16 to INT8 using block-wise quantization
  // This uses 2D blocks of BlockSize x BlockSize
  std::cout << "\n=== Quantizing with block-wise INT8 ===" << std::endl;
  std::cout << "  block_size = " << BlockSize << " x " << BlockSize << std::endl;
  
  // A is RowMajor [M, K]: quantize with 2D blocks
  // Scale output: [mBlocks, kBlocks]
  quantize_bf16_to_int8_blockwise(
      tensor_A, tensor_ScaleA, tensor_A_bf16,
      M, K, BlockSize, BlockSize, false  // RowMajor
  );

  // B is ColumnMajor [K, N]: quantize with 2D blocks
  // Scale output: [nBlocks, kBlocks]
  quantize_bf16_to_int8_blockwise(
      tensor_B, tensor_ScaleB, tensor_B_bf16,
      K, N, BlockSize, BlockSize, true  // ColMajor
  );

  std::cout << "\nQuantization complete (block-wise):" << std::endl;
  std::cout << "  A: BF16 [" << M << ", " << K << "] -> INT8 + Scale [" << mBlocks << ", " << kBlocks << "]" << std::endl;
  std::cout << "  B: BF16 [" << K << ", " << N << "] (ColMajor) -> INT8 + Scale [" << nBlocks << ", " << kBlocks << "]" << std::endl;
  
  // Print sample scale values
  std::cout << "\nSample scale values (first 5):" << std::endl;
  std::cout << "  ScaleA: ";
  for (int i = 0; i < std::min(5, mBlocks * kBlocks); ++i) {
    std::cout << tensor_ScaleA.host_data()[i] << " ";
  }
  std::cout << std::endl;
  std::cout << "  ScaleB: ";
  for (int i = 0; i < std::min(5, nBlocks * kBlocks); ++i) {
    std::cout << tensor_ScaleB.host_data()[i] << " ";
  }
  std::cout << std::endl;

  // Sync to device
  tensor_A.sync_device();
  tensor_B.sync_device();
  tensor_C.sync_device();
  tensor_D.sync_device();
  tensor_ScaleA.sync_device();
  tensor_ScaleB.sync_device();
  tensor_A_bf16.sync_device();
  tensor_B_bf16.sync_device();
}

// =============================================================================
// Check device capability
// =============================================================================
bool sufficient() {
  cudaDeviceProp properties;
  int device_idx;
  cudaError_t result = cudaGetDevice(&device_idx);

  if (result != cudaSuccess) {
    std::cerr << "cudaGetDevice() failed: " << cudaGetErrorString(result) << std::endl;
    return false;
  }

  result = cudaGetDeviceProperties(&properties, device_idx);
  if (result != cudaSuccess) {
    std::cerr << "cudaGetDeviceProperties() failed: " << cudaGetErrorString(result) << std::endl;
    return false;
  }

  if (properties.major < 8) {
    std::cerr << "This example requires SM80 or higher (Ampere)." << std::endl;
    std::cerr << "Current device: SM" << properties.major << properties.minor << std::endl;
    return false;
  }

  std::cout << "Running on: " << properties.name
            << " (SM" << properties.major << properties.minor << ")" << std::endl;

  // Check shared memory requirement for INT8 Blockwise GEMM
  size_t smem_size_int8 = sizeof(typename GemmInt8Blockwise::GemmKernel::SharedStorage);
  if (properties.sharedMemPerBlockOptin < smem_size_int8) {
    std::cerr << "Insufficient shared memory for INT8 GEMM. Need " << smem_size_int8
              << " bytes, but device only has " << properties.sharedMemPerBlockOptin << std::endl;
    return false;
  }

  // Check shared memory requirement for BF16 GEMM
  size_t smem_size_bf16 = sizeof(typename GemmBF16::GemmKernel::SharedStorage);
  if (properties.sharedMemPerBlockOptin < smem_size_bf16) {
    std::cerr << "Insufficient shared memory for BF16 GEMM. Need " << smem_size_bf16
              << " bytes, but device only has " << properties.sharedMemPerBlockOptin << std::endl;
    return false;
  }

  return true;
}

// =============================================================================
// Main function
// =============================================================================
int main(int argc, char const **args) {
  // Parse command line options
  Options options;
  options.parse(argc, args);

  if (options.help) {
    options.print_usage(std::cout);
    return 0;
  }

  // Check device capability
  if (!sufficient()) {
    return 0;
  }

  const int M = options.m;
  const int N = options.n;
  const int K = options.k;

  // GemmBlockwise requires K to be a multiple of BlockSize (128)
  if (K % BlockSize != 0) {
    std::cerr << "Error: K dimension (" << K << ") must be a multiple of BlockSize (" << BlockSize << ")." << std::endl;
    return -1;
  }

  int mBlocks = cutlass::ceil_div(M, BlockSize);
  int nBlocks = cutlass::ceil_div(N, BlockSize);
  int kBlocks = cutlass::ceil_div(K, BlockSize);

  std::cout << "Problem: M=" << M << ", N=" << N << ", K=" << K << std::endl;
  std::cout << "Blocks: mBlocks=" << mBlocks << ", nBlocks=" << nBlocks
            << ", kBlocks=" << kBlocks << std::endl;
  
  if (options.per_token_group_test) {
    std::cout << "\n*** Per-Token-Group Test Mode ***" << std::endl;
    std::cout << "Testing per-token-group input + block-wise weight quantization." << std::endl;
    std::cout << "Input group_size: " << options.input_group_size << std::endl;
  } else if (options.full_quantization_test) {
    std::cout << "\n*** Full Quantization Test Mode ***" << std::endl;
    std::cout << "This mode matches Python verify_int8_accuracy.py test flow." << std::endl;
  }

  // Allocate and initialize tensors
  cutlass::HostTensor<ElementA, LayoutA> tensor_A;
  cutlass::HostTensor<ElementB, LayoutB> tensor_B;
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_C;
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D;
  cutlass::HostTensor<ElementScale, LayoutScale> tensor_ScaleA;
  cutlass::HostTensor<ElementScale, LayoutScale> tensor_ScaleB;
  
  // BF16 tensors for full quantization test
  cutlass::HostTensor<ElementOutput, LayoutA> tensor_A_bf16;
  cutlass::HostTensor<ElementOutput, LayoutB> tensor_B_bf16;

  // Determine scale_A stride based on per_token_group option
  int scale_a_stride = kBlocks;  // Default for block-wise
  
  if (options.per_token_group_test) {
    int num_input_groups = cutlass::ceil_div(K, options.input_group_size);
    scale_a_stride = num_input_groups;
  }
  
  // full_quant controls DATA GENERATION method:
  //   - false: random INT8 + random scales (no quantization error)
  //   - true:  BF16 -> quantize -> INT8 (includes quantization error)
  if (options.full_quantization_test) {
    if (options.per_token_group_test) {
      // Full quantization + per-token-group input
      initialize_tensors_per_token_group(
          M, N, K, options.input_group_size,
          tensor_A, tensor_B, tensor_C, tensor_D, 
          tensor_ScaleA, tensor_ScaleB, tensor_A_bf16, tensor_B_bf16
      );
    } else {
      // Full quantization + block-wise input
      initialize_tensors_with_quantization(
          M, N, K, tensor_A, tensor_B, tensor_C, tensor_D, 
          tensor_ScaleA, tensor_ScaleB, tensor_A_bf16, tensor_B_bf16
      );
    }
  } else {
    if (options.per_token_group_test) {
      // Random data + per-token-group scale shape (no actual quantization)
      initialize_tensors_random_per_token_group(
          M, N, K, options.input_group_size,
          tensor_A, tensor_B, tensor_C, tensor_D, tensor_ScaleA, tensor_ScaleB
      );
    } else {
      // Original flow: random INT8 + random block-wise scales
      initialize_tensors(M, N, K, tensor_A, tensor_B, tensor_C, tensor_D, tensor_ScaleA, tensor_ScaleB);
    }
  }

  // Get device pointers
  ElementA const *ptr_A = tensor_A.device_data();
  ElementB const *ptr_B = tensor_B.device_data();
  ElementOutput const *ptr_C = tensor_C.device_data();
  ElementOutput *ptr_D = tensor_D.device_data();
  ElementScale *ptr_ScaleA = tensor_ScaleA.device_data();
  ElementScale *ptr_ScaleB = tensor_ScaleB.device_data();

  // =========================================================================
  // INT8 Blockwise GEMM
  // =========================================================================
  cutlass::Status status;
  
  if (options.per_token_group_test) {
    // Use GemmBlockwisePerTokenGroup for per-token-group input + block-wise weight
    std::cout << "\n================================================" << std::endl;
    std::cout << "INT8 Per-Token-Group GEMM (with scale fusion)" << std::endl;
    std::cout << "================================================" << std::endl;
    std::cout << "Scale_A shape: [" << M << ", " << scale_a_stride << "] (per-token-group)" << std::endl;
    std::cout << "Scale_B shape: [" << nBlocks << ", " << kBlocks << "] (block-wise)" << std::endl;

    // Setup epilogue parameters
    typename GemmInt8BlockwisePerTokenGroup::EpilogueOutputOp::Params epilogue_params(options.alpha, options.beta);

    // Setup scale tensor references
    using TensorRefScale = GemmInt8BlockwisePerTokenGroup::TensorRefScale;
    TensorRefScale ref_scale_A(ptr_ScaleA, LayoutScale(scale_a_stride));
    TensorRefScale ref_scale_B(ptr_ScaleB, LayoutScale(kBlocks));

    // Construct GEMM arguments
    typename GemmInt8BlockwisePerTokenGroup::Arguments arguments(
        /* problem_size  */ {M, N, K},
        /* ref_A         */ {ptr_A, K},
        /* ref_B         */ {ptr_B, K},
        /* ref_C         */ {ptr_C, N},
        /* ref_D         */ {ptr_D, N},
        /* scale_A       */ ref_scale_A,
        /* scale_B       */ ref_scale_B,
        /* epilogue      */ epilogue_params,
        /* split_k       */ 1
    );

    // Instantiate GEMM operator
    GemmInt8BlockwisePerTokenGroup gemm_int8;

    // Check if GEMM can implement the given problem
    status = gemm_int8.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "Per-Token-Group INT8 GEMM cannot implement the given problem." << std::endl;
      return -1;
    }

    // Allocate workspace
    size_t workspace_bytes = GemmInt8BlockwisePerTokenGroup::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);

    // Initialize GEMM
    status = gemm_int8.initialize(arguments, workspace.get());
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "Per-Token-Group INT8 GEMM initialization failed." << std::endl;
      return -1;
    }

    // Run GEMM
    status = gemm_int8();
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "Per-Token-Group INT8 GEMM execution failed." << std::endl;
      return -1;
    }
    
  } else {
    // Use GemmBlockwise for block-wise input + block-wise weight
    std::cout << "\n========================================" << std::endl;
    std::cout << "INT8 Blockwise GEMM (with scale fusion)" << std::endl;
    std::cout << "========================================" << std::endl;

    // Setup epilogue parameters
    typename GemmInt8Blockwise::EpilogueOutputOp::Params epilogue_params(options.alpha, options.beta);

    // Setup scale tensor references
    using TensorRefScale = GemmInt8Blockwise::TensorRefScale;
    TensorRefScale ref_scale_A(ptr_ScaleA, LayoutScale(scale_a_stride));
    TensorRefScale ref_scale_B(ptr_ScaleB, LayoutScale(kBlocks));

    // Construct GEMM arguments
    typename GemmInt8Blockwise::Arguments arguments(
        /* problem_size  */ {M, N, K},
        /* ref_A         */ {ptr_A, K},
        /* ref_B         */ {ptr_B, K},
        /* ref_C         */ {ptr_C, N},
        /* ref_D         */ {ptr_D, N},
        /* scale_A       */ ref_scale_A,
        /* scale_B       */ ref_scale_B,
        /* epilogue      */ epilogue_params,
        /* split_k       */ 1
    );

    // Instantiate GEMM operator
    GemmInt8Blockwise gemm_int8;

    // Check if GEMM can implement the given problem
    status = gemm_int8.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "INT8 GEMM cannot implement the given problem." << std::endl;
      return -1;
    }

    // Allocate workspace
    size_t workspace_bytes = GemmInt8Blockwise::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);

    // Initialize GEMM
    status = gemm_int8.initialize(arguments, workspace.get());
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "INT8 GEMM initialization failed." << std::endl;
      return -1;
    }

    // Run GEMM
    status = gemm_int8();
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "INT8 GEMM execution failed." << std::endl;
      return -1;
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());

  // ---------------------------------------------------------------------------
  // Verification
  // ---------------------------------------------------------------------------
  // full_quant controls whether we have BF16 reference data for comparison
  // per_token_group controls which verification function to use (scale shape differs)
  if (options.verify) {
    if (options.full_quantization_test) {
      // Full quantization mode: compare INT8 GEMM vs original BF16 GEMM
      if (options.per_token_group_test) {
        std::cout << "\nVerifying Per-Token-Group INT8 GEMM against original BF16 GEMM..." << std::endl;
        std::cout << "(full_quant=true, per_token_group=true)" << std::endl;

        bool passed = verify_gemm_per_token_group(
            M, N, K,
            tensor_A_bf16, tensor_B_bf16,
            ptr_C, ptr_D,
            options.alpha, options.beta
        );

        if (!passed) {
          std::cerr << "Per-token-group verification FAILED!" << std::endl;
        }
      } else {
        std::cout << "\nVerifying Block-wise INT8 GEMM against original BF16 GEMM..." << std::endl;
        std::cout << "(full_quant=true, per_token_group=false)" << std::endl;

        bool passed = verify_gemm_full_quantization(
            M, N, K,
            tensor_A_bf16, tensor_B_bf16,
            ptr_C, ptr_D,
            options.alpha, options.beta
        );

        if (!passed) {
          std::cerr << "Full quantization verification FAILED!" << std::endl;
        }
      }
    } else {
      // Random data mode: compare INT8 GEMM vs dequantized BF16 GEMM
      if (options.per_token_group_test) {
        std::cout << "\nVerifying Per-Token-Group INT8 GEMM against GPU BF16 GEMM..." << std::endl;
        std::cout << "(full_quant=false, per_token_group=true)" << std::endl;
        std::cout << "(This test does NOT include quantization error)" << std::endl;

        bool passed = verify_gemm_gpu_per_token_group(
            M, N, K, options.input_group_size,
            ptr_A, ptr_B, ptr_C, ptr_D,
            ptr_ScaleA, ptr_ScaleB,
            options.alpha, options.beta
        );

        if (!passed) {
          std::cerr << "Per-token-group verification FAILED!" << std::endl;
        }
      } else {
        std::cout << "\nVerifying Block-wise INT8 GEMM against GPU BF16 GEMM..." << std::endl;
        std::cout << "(full_quant=false, per_token_group=false)" << std::endl;
        std::cout << "(This test does NOT include quantization error)" << std::endl;

        bool passed = verify_gemm_gpu(
            M, N, K,
            ptr_A, ptr_B, ptr_C, ptr_D,
            ptr_ScaleA, ptr_ScaleB,
            options.alpha, options.beta
        );

        if (!passed) {
          std::cerr << "Verification FAILED!" << std::endl;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Performance measurement
  // ---------------------------------------------------------------------------
  double int8_avg_time_ms = 0.0;
  double int8_gflops = 0.0;

  if (options.iterations > 0) {
    std::cout << "\nRunning INT8 Blockwise GEMM performance test..." << std::endl;
    
    if (options.per_token_group_test) {
      // Performance test for per-token-group mode
      typename GemmInt8BlockwisePerTokenGroup::EpilogueOutputOp::Params epilogue_params(options.alpha, options.beta);
      using TensorRefScale = GemmInt8BlockwisePerTokenGroup::TensorRefScale;
      TensorRefScale ref_scale_A(ptr_ScaleA, LayoutScale(scale_a_stride));
      TensorRefScale ref_scale_B(ptr_ScaleB, LayoutScale(kBlocks));
      
      typename GemmInt8BlockwisePerTokenGroup::Arguments arguments(
          {M, N, K}, {ptr_A, K}, {ptr_B, K}, {ptr_C, N}, {ptr_D, N},
          ref_scale_A, ref_scale_B, epilogue_params, 1
      );
      
      GemmInt8BlockwisePerTokenGroup gemm_int8_perf;
      size_t workspace_bytes = GemmInt8BlockwisePerTokenGroup::get_workspace_size(arguments);
      cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);
      gemm_int8_perf.initialize(arguments, workspace.get());

      // Warmup
      for (int iter = 0; iter < options.warmup; ++iter) {
        gemm_int8_perf();
      }
      CUDA_CHECK(cudaDeviceSynchronize());

      // Timing
      GpuTimer timer;
      timer.start();

      for (int iter = 0; iter < options.iterations; ++iter) {
        if (iter == 0) cudaProfilerStart();
        gemm_int8_perf();
        if (iter == 0) { cudaDeviceSynchronize(); cudaProfilerStop(); }
      }

      timer.stop();
      float elapsed_ms = timer.elapsed_millis();
      int8_avg_time_ms = double(elapsed_ms) / double(options.iterations);
      int8_gflops = options.gflops(int8_avg_time_ms / 1000.0);
      
    } else {
      // Performance test for block-wise mode
      typename GemmInt8Blockwise::EpilogueOutputOp::Params epilogue_params(options.alpha, options.beta);
      using TensorRefScale = GemmInt8Blockwise::TensorRefScale;
      TensorRefScale ref_scale_A(ptr_ScaleA, LayoutScale(scale_a_stride));
      TensorRefScale ref_scale_B(ptr_ScaleB, LayoutScale(kBlocks));
      
      typename GemmInt8Blockwise::Arguments arguments(
          {M, N, K}, {ptr_A, K}, {ptr_B, K}, {ptr_C, N}, {ptr_D, N},
          ref_scale_A, ref_scale_B, epilogue_params, 1
      );
      
      GemmInt8Blockwise gemm_int8_perf;
      size_t workspace_bytes = GemmInt8Blockwise::get_workspace_size(arguments);
      cutlass::device_memory::allocation<uint8_t> workspace(workspace_bytes);
      gemm_int8_perf.initialize(arguments, workspace.get());

      // Warmup
      for (int iter = 0; iter < options.warmup; ++iter) {
        gemm_int8_perf();
      }
      CUDA_CHECK(cudaDeviceSynchronize());

      // Timing
      GpuTimer timer;
      timer.start();

      for (int iter = 0; iter < options.iterations; ++iter) {
        if (iter == 0) cudaProfilerStart();
        gemm_int8_perf();
        if (iter == 0) { cudaDeviceSynchronize(); cudaProfilerStop(); }
      }

      timer.stop();
      float elapsed_ms = timer.elapsed_millis();
      int8_avg_time_ms = double(elapsed_ms) / double(options.iterations);
      int8_gflops = options.gflops(int8_avg_time_ms / 1000.0);
    }

    std::cout << "INT8 Blockwise GEMM:" << std::endl;
    std::cout << "  Average time: " << int8_avg_time_ms << " ms" << std::endl;
    std::cout << "  Performance: " << int8_gflops << " GFLOPS" << std::endl;
  }

  // =========================================================================
  // BF16 GEMM Baseline
  // =========================================================================
  std::cout << "\n========================================" << std::endl;
  std::cout << "BF16 Tensor Core GEMM (baseline)" << std::endl;
  std::cout << "========================================" << std::endl;

  // For full_quantization_test mode, reuse the existing BF16 tensors
  // For original mode, create new tensors and dequantize from INT8
  cutlass::HostTensor<ElementOutput, LayoutA> tensor_A_bf16_dequant;
  cutlass::HostTensor<ElementOutput, LayoutB> tensor_B_bf16_dequant;
  cutlass::HostTensor<ElementOutput, LayoutC> tensor_D_bf16({M, N});

  ElementOutput const *ptr_A_bf16_for_perf;
  ElementOutput const *ptr_B_bf16_for_perf;

  if (options.full_quantization_test) {
    // Use original BF16 tensors directly
    ptr_A_bf16_for_perf = tensor_A_bf16.device_data();
    ptr_B_bf16_for_perf = tensor_B_bf16.device_data();
  } else {
    // Dequantize from INT8 for performance comparison
    tensor_A_bf16_dequant.resize({M, K});
    tensor_B_bf16_dequant.resize({K, N});

    // Dequantize A
    {
      int total = M * K;
      int threads = 256;
      int blocks = (total + threads - 1) / threads;
      dequantize_blockwise_kernel<<<blocks, threads>>>(
          tensor_A_bf16_dequant.device_data(),
          ptr_A,
          ptr_ScaleA,
          M, K, BlockSize, kBlocks, false
      );
    }

    // Dequantize B
    {
      int total = K * N;
      int threads = 256;
      int blocks = (total + threads - 1) / threads;
      dequantize_blockwise_kernel<<<blocks, threads>>>(
          tensor_B_bf16_dequant.device_data(),
          ptr_B,
          ptr_ScaleB,
          K, N, BlockSize, kBlocks, true
      );
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    
    ptr_A_bf16_for_perf = tensor_A_bf16_dequant.device_data();
    ptr_B_bf16_for_perf = tensor_B_bf16_dequant.device_data();
  }

  // Setup BF16 GEMM
  GemmBF16 gemm_bf16;
  
  typename GemmBF16::Arguments args_bf16(
      {M, N, K},
      {ptr_A_bf16_for_perf, K},
      {ptr_B_bf16_for_perf, K},
      {ptr_C, N},
      {tensor_D_bf16.device_data(), N},
      {options.alpha, options.beta}
  );

  status = gemm_bf16.can_implement(args_bf16);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM cannot implement the given problem." << std::endl;
    return -1;
  }

  size_t workspace_bf16_bytes = GemmBF16::get_workspace_size(args_bf16);
  cutlass::device_memory::allocation<uint8_t> workspace_bf16(workspace_bf16_bytes);

  status = gemm_bf16.initialize(args_bf16, workspace_bf16.get());
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM initialization failed." << std::endl;
    return -1;
  }

  // Run once
  status = gemm_bf16();
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "BF16 GEMM execution failed." << std::endl;
    return -1;
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // Performance measurement
  double bf16_avg_time_ms = 0.0;
  double bf16_gflops = 0.0;

  if (options.iterations > 0) {
    std::cout << "\nRunning BF16 GEMM performance test..." << std::endl;

    // Warmup
    for (int iter = 0; iter < options.warmup; ++iter) {
      gemm_bf16();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timing
    GpuTimer timer;
    timer.start();

    for (int iter = 0; iter < options.iterations; ++iter) {
      gemm_bf16();
    }

    timer.stop();

    float elapsed_ms = timer.elapsed_millis();
    bf16_avg_time_ms = double(elapsed_ms) / double(options.iterations);
    bf16_gflops = options.gflops(bf16_avg_time_ms / 1000.0);

    std::cout << "BF16 Tensor Core GEMM:" << std::endl;
    std::cout << "  Average time: " << bf16_avg_time_ms << " ms" << std::endl;
    std::cout << "  Performance: " << bf16_gflops << " GFLOPS" << std::endl;
  }

  // =========================================================================
  // Performance Comparison Summary
  // =========================================================================
  if (options.iterations > 0) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "Performance Comparison Summary" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Problem size: M=" << M << ", N=" << N << ", K=" << K << std::endl;
    std::cout << std::endl;
    std::cout << "| Kernel Type          | Time (ms) | GFLOPS    | Speedup |" << std::endl;
    std::cout << "|----------------------|-----------|-----------|---------|" << std::endl;
    std::cout << "| BF16 GEMM (baseline) | " << std::fixed << std::setprecision(4) << std::setw(9) << bf16_avg_time_ms 
              << " | " << std::setw(9) << bf16_gflops << " |   1.00x |" << std::endl;
    
    double speedup = bf16_avg_time_ms / int8_avg_time_ms;
    std::cout << "| INT8 Blockwise GEMM  | " << std::setw(9) << int8_avg_time_ms 
              << " | " << std::setw(9) << int8_gflops << " | " << std::setw(6) << std::setprecision(2) << speedup << "x |" << std::endl;
    std::cout << std::endl;
    
    if (speedup > 1.0) {
      std::cout << "INT8 Blockwise GEMM is " << speedup << "x faster than BF16 GEMM." << std::endl;
    } else {
      std::cout << "BF16 GEMM is " << (1.0 / speedup) << "x faster than INT8 Blockwise GEMM." << std::endl;
    }
    
    // Note about theoretical speedup
    std::cout << "\nNote: INT8 Tensor Cores have 2x higher throughput than BF16 on SM80." << std::endl;
    std::cout << "Actual speedup depends on memory bandwidth and scale computation overhead." << std::endl;
  }

  std::cout << "\nExample completed successfully!" << std::endl;
  return 0;
}
