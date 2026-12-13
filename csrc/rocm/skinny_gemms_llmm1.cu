// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the LLMM1 skinny GEMM; kernels in skinny_gemms.cuh.
#include "skinny_gemms.cuh"
#include "skinny_gemms_contract.h"

torch::stable::Tensor LLMM1(torch::stable::Tensor& in_a,
                            torch::stable::Tensor& in_b,
                            const int64_t rows_per_block) {
  STD_TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() &&
                      in_a.device() == in_b.device(),
                  "LLMM1 operands must share a CUDA/HIP device");
  STD_TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2,
                  "LLMM1 operands must be matrices");
  const auto M = in_a.size(0);
  const auto K = in_a.size(1);
  const auto N = in_b.size(0);
  STD_TORCH_CHECK(in_b.size(1) == K,
                  "LLMM1 inner dimensions must match");
  STD_TORCH_CHECK(in_a.is_contiguous() && in_b.is_contiguous() &&
                      in_a.stride(1) == 1 && in_b.stride(1) == 1 &&
                      in_a.stride(0) == K && in_b.stride(0) == K,
                  "LLMM1 requires dense row-major operands");
  STD_TORCH_CHECK(vllm::skinny_contract::vector_width_ok(
                      K, K, K,
                      reinterpret_cast<uintptr_t>(in_a.const_data_ptr()),
                      reinterpret_cast<uintptr_t>(in_b.const_data_ptr()), 8),
                  "LLMM1 requires aligned operands and K divisible by 8");
  STD_TORCH_CHECK(in_a.scalar_type() == in_b.scalar_type(),
                  "in_a and in_b must have the same dtype, got ",
                  in_a.scalar_type(), " and ", in_b.scalar_type());
  STD_TORCH_CHECK(
      in_b.scalar_type() == torch::headeronly::ScalarType::Half ||
          in_b.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "only float16 and bfloat16 are supported, got ", in_b.scalar_type());

  const torch::stable::accelerator::DeviceGuard device_guard(
      in_b.get_device_index());
  const auto* props = get_device_prop();
  const int NUM_THREADS = vllm::skinny_contract::llmm1_threads(
      M, K, N, rows_per_block, props->warpSize, props->maxThreadsPerBlock,
      props->maxGridSize[0]);
  STD_TORCH_CHECK(NUM_THREADS > 0, "LLMM1 unsupported launch geometry");
  const int NUM_BLOCKS = static_cast<int>(M / rows_per_block);
  auto out_c = torch::stable::empty({N, M}, in_b.scalar_type(), std::nullopt,
                                    in_b.device());

  const cudaStream_t stream = get_current_cuda_stream(in_b.get_device_index());

  // call the kernel function...
  VLLM_STABLE_DISPATCH_HALF_TYPES(in_b.scalar_type(), "LLGemm1", [&] {
    auto a_ptr = in_a.const_data_ptr<scalar_t>();
    auto b_ptr = in_b.const_data_ptr<scalar_t>();
    auto c_ptr = out_c.mutable_data_ptr<scalar_t>();
    if (rows_per_block == 2) {
      LLGemm1_kernel<scalar_t, 2>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 4) {
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 8) {
      LLGemm1_kernel<scalar_t, 8>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 16) {
      LLGemm1_kernel<scalar_t, 16>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    }
  });

  return out_c;
}
