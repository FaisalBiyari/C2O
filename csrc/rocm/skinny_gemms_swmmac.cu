// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the SWMMAC skinny GEMM; kernels in skinny_gemms.cuh.
#include "skinny_gemms.cuh"
#include "skinny_gemms_quant_contract.h"

torch::stable::Tensor swmmacGEMM(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias,
    const int64_t logical_M, const int64_t CuCount) {
  STD_TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda(),
                  "swmmacGEMM inputs must be CUDA tensors");
  STD_TORCH_CHECK(
      in_b.scalar_type() == torch::headeronly::ScalarType::Half ||
          in_b.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "B must be FP16 or BF16");
  STD_TORCH_CHECK(in_a.scalar_type() == in_b.scalar_type(),
                  "A and B must use the same dtype");
  STD_TORCH_CHECK(in_b.dim() == 2, "B must be a 2D tensor");
  STD_TORCH_CHECK(in_a.dim() == 2, "A must be a 2D tensor");
  STD_TORCH_CHECK(in_a.device() == in_b.device(),
                  "A and B must be on the same device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      in_a.get_device_index());
  using namespace vllm::skinny_contract;
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(swmmac_arch(props->gcnArchName) && props->warpSize == 32 &&
                      props->maxThreadsPerBlock >= 128,
                  "swmmacGEMM requires GFX1200/1201 wave32");
  STD_TORCH_CHECK(in_a.is_contiguous(), "A must be contiguous");
  STD_TORCH_CHECK(in_b.is_contiguous(), "B must be contiguous");

  constexpr int tile_columns = 16;
  constexpr int m_tiles_per_wave = 1;
  constexpr int load_group = 4;
  constexpr int columns_per_wave = tile_columns * m_tiles_per_wave;
  constexpr int k_per_instruction = 32;
  constexpr int split_k = 4;
  constexpr int regular_waves_per_block = 4;
  constexpr int threads_per_wave = 32;

  const int64_t m = in_b.size(0), k = in_b.size(1), n = in_a.size(0);
  STD_TORCH_CHECK(logical_M == m && n >= 5 && n <= 8 &&
                      in_a.size(1) == k && in_a.stride(0) == k &&
                      in_b.stride(0) == k && in_a.stride(1) == 1 &&
                      in_b.stride(1) == 1 && k % k_per_instruction == 0 &&
                      quant_geometry(m, k, n, k, k, k, CuCount,
                                     props->maxGridSize[0], 8),
                  "swmmacGEMM invalid dimensions, strides or CU count");
  STD_TORCH_CHECK(std::min((m + 15) / 16, CuCount * 8) <=
                      props->maxGridSize[0],
                  "swmmacGEMM grid exceeds device limit");
  STD_TORCH_CHECK(aligned_address(
                      reinterpret_cast<uintptr_t>(in_a.const_data_ptr()), 16) &&
                      aligned_address(
                          reinterpret_cast<uintptr_t>(in_b.const_data_ptr()), 16),
                  "swmmacGEMM requires 16-byte aligned operands");

  const int M = static_cast<int>(m), K = static_cast<int>(k);
  const int N = static_cast<int>(n), A_stride = K;
  const bool has_bias = in_bias.has_value();

  if (has_bias) {
    STD_TORCH_CHECK(in_bias->is_cuda(), "bias must be a CUDA tensor");
    STD_TORCH_CHECK(in_bias->device() == in_a.device(),
                    "bias and A must be on the same device");
    STD_TORCH_CHECK(in_bias->scalar_type() == in_a.scalar_type(),
                    "bias and A must use the same dtype");
    STD_TORCH_CHECK(in_bias->is_contiguous(), "bias must be contiguous");
    STD_TORCH_CHECK(in_bias->dim() == 1 || in_bias->dim() == 2,
                    "bias must be a 1D or 2D tensor");
  }

  // Bias may be scalar, per-column, per-row, or full [N, M]. Bx is the
  // logical bias width used by swmmac_bias_index().
  const int64_t bx = !has_bias ? 1 : in_bias->size(in_bias->dim() - 1);
  const int64_t by = !has_bias || in_bias->dim() == 1 ? 1 : in_bias->size(0);
  STD_TORCH_CHECK((bx == 1 || bx == M) && (by == 1 || by == N),
                  "bias must be broadcastable to the [N, M] output");
  const int Bx = static_cast<int>(bx), By = static_cast<int>(by);

  auto out_c = torch::stable::empty({N, M}, in_a.scalar_type(), std::nullopt,
                                    in_a.device());

  const auto ceil_div = [](const int value, const int divisor) {
    return (value + divisor - 1) / divisor;
  };

  const int cu_count = static_cast<int>(CuCount);
  const int total_num_kblocks = K / k_per_instruction;

  const int regular_columns_per_block =
      regular_waves_per_block * columns_per_wave;

  const int regular_workgroups = ceil_div(M, regular_columns_per_block);
  const int regular_useful_waves = ceil_div(M, columns_per_wave);

  // Use split-K when regular M tiling does not create enough waves to fill
  // the GPU and K is long enough to make splitting worthwhile.
  const bool regular_is_underfilled = regular_useful_waves < cu_count * 4;
  const bool splitk_is_profitable = total_num_kblocks >= 64;
  const bool use_splitk = regular_is_underfilled && splitk_is_profitable;

  const cudaStream_t stream = get_current_cuda_stream(in_a.get_device_index());

#define VLLM_LAUNCH_SWMMAC_REGULAR(_N, _HAS_BIAS, _ALIGNED)                    \
  swmmacGemmRegular<fptype, _N, _HAS_BIAS, load_group, _ALIGNED, tile_columns, \
                    m_tiles_per_wave, k_per_instruction,                       \
                    regular_waves_per_block, threads_per_wave>                 \
      <<<grid, block, 0, stream>>>(K, A_stride, M, Bx, By, A, B, BIAS, C)

#define VLLM_DISPATCH_SWMMAC_REGULAR(_N, _HAS_BIAS)     \
  do {                                                  \
    if (aligned_regular) {                              \
      VLLM_LAUNCH_SWMMAC_REGULAR(_N, _HAS_BIAS, true);  \
    } else {                                            \
      VLLM_LAUNCH_SWMMAC_REGULAR(_N, _HAS_BIAS, false); \
    }                                                   \
  } while (0)

#define VLLM_DISPATCH_SWMMAC_REGULAR_BY_N(_HAS_BIAS)  \
  do {                                                \
    switch (N) {                                      \
      case 5:                                         \
        VLLM_DISPATCH_SWMMAC_REGULAR(5, _HAS_BIAS);   \
        break;                                        \
      case 6:                                         \
        VLLM_DISPATCH_SWMMAC_REGULAR(6, _HAS_BIAS);   \
        break;                                        \
      case 7:                                         \
        VLLM_DISPATCH_SWMMAC_REGULAR(7, _HAS_BIAS);   \
        break;                                        \
      case 8:                                         \
        VLLM_DISPATCH_SWMMAC_REGULAR(8, _HAS_BIAS);   \
        break;                                        \
      default:                                        \
        STD_TORCH_CHECK(false, "unsupported N: ", N); \
    }                                                 \
  } while (0)

#define VLLM_LAUNCH_SWMMAC_SPLITK(_N, _HAS_BIAS, _ALIGNED)                     \
  swmmacGemmSplitK<fptype, _N, _HAS_BIAS, split_k, load_group, _ALIGNED,       \
                   tile_columns, m_tiles_per_wave, k_per_instruction, split_k, \
                   threads_per_wave>                                           \
      <<<fused_splitk_grid, fused_splitk_block, 0, stream>>>(                  \
          K, A_stride, M, Bx, By, A, B, BIAS, C)

#define VLLM_DISPATCH_SWMMAC_SPLITK(_N, _HAS_BIAS)     \
  do {                                                 \
    if (aligned_splitk) {                              \
      VLLM_LAUNCH_SWMMAC_SPLITK(_N, _HAS_BIAS, true);  \
    } else {                                           \
      VLLM_LAUNCH_SWMMAC_SPLITK(_N, _HAS_BIAS, false); \
    }                                                  \
  } while (0)

#define VLLM_DISPATCH_SWMMAC_SPLITK_BY_N(_HAS_BIAS)   \
  do {                                                \
    switch (N) {                                      \
      case 5:                                         \
        VLLM_DISPATCH_SWMMAC_SPLITK(5, _HAS_BIAS);    \
        break;                                        \
      case 6:                                         \
        VLLM_DISPATCH_SWMMAC_SPLITK(6, _HAS_BIAS);    \
        break;                                        \
      case 7:                                         \
        VLLM_DISPATCH_SWMMAC_SPLITK(7, _HAS_BIAS);    \
        break;                                        \
      case 8:                                         \
        VLLM_DISPATCH_SWMMAC_SPLITK(8, _HAS_BIAS);    \
        break;                                        \
      default:                                        \
        STD_TORCH_CHECK(false, "unsupported N: ", N); \
    }                                                 \
  } while (0)

  VLLM_STABLE_DISPATCH_HALF_TYPES(in_a.scalar_type(), "swmmacGEMM", [&] {
    using fptype = typename scalar<scalar_t>::type;

    const auto* B = reinterpret_cast<const fptype*>(in_b.const_data_ptr());
    const auto* A = reinterpret_cast<const fptype*>(in_a.const_data_ptr());

    const auto* BIAS =
        has_bias ? reinterpret_cast<const fptype*>(in_bias->const_data_ptr())
                 : nullptr;

    auto* C = reinterpret_cast<fptype*>(out_c.mutable_data_ptr());

    if (!use_splitk) {
      const int grid_x =
          std::max(1, std::min(regular_workgroups, cu_count * 2));

      const dim3 grid(grid_x);
      const dim3 block(threads_per_wave, regular_waves_per_block);

      const bool aligned_regular = total_num_kblocks % load_group == 0;

      if (has_bias) {
        VLLM_DISPATCH_SWMMAC_REGULAR_BY_N(true);
      } else {
        VLLM_DISPATCH_SWMMAC_REGULAR_BY_N(false);
      }

      return;
    }

    const int fused_splitk_workgroups = ceil_div(M, columns_per_wave);

    const int fused_splitk_grid_x =
        std::max(1, std::min(fused_splitk_workgroups, cu_count * split_k * 2));

    const dim3 fused_splitk_grid(fused_splitk_grid_x);
    const dim3 fused_splitk_block(threads_per_wave, split_k);

    const bool aligned_splitk = total_num_kblocks % split_k == 0 &&
                                (total_num_kblocks / split_k) % load_group == 0;

    if (has_bias) {
      VLLM_DISPATCH_SWMMAC_SPLITK_BY_N(true);
    } else {
      VLLM_DISPATCH_SWMMAC_SPLITK_BY_N(false);
    }
  });

#undef VLLM_LAUNCH_SWMMAC_REGULAR
#undef VLLM_DISPATCH_SWMMAC_REGULAR
#undef VLLM_DISPATCH_SWMMAC_REGULAR_BY_N
#undef VLLM_LAUNCH_SWMMAC_SPLITK
#undef VLLM_DISPATCH_SWMMAC_SPLITK
#undef VLLM_DISPATCH_SWMMAC_SPLITK_BY_N

  return out_c;
}
