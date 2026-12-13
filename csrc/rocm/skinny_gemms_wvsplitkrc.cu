// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitKrc skinny GEMM; kernels in
// skinny_gemms.cuh.
#include <optional>
#include <stdexcept>
#include <string>

#include "skinny_gemms.cuh"
#include "skinny_gemms_contract.h"

torch::stable::Tensor wvSplitKrc(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias,
    const int64_t CuCount) {
  static constexpr bool _DTRMNSTC = true;
  STD_TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() &&
                      in_a.device() == in_b.device(),
                  "wvSplitKrc operands must share a CUDA/HIP device");
  STD_TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2,
                  "wvSplitKrc operands must be matrices");
  const int64_t M_in = in_b.size(0);
  const int64_t N_in = in_a.size(0);
  const int64_t K_in = in_b.size(1);
  const int64_t Kap_in = in_a.stride(0);
  STD_TORCH_CHECK(in_a.size(1) == K_in && in_a.stride(1) == 1 &&
                      in_b.is_contiguous() && in_b.stride(1) == 1 &&
                      in_b.stride(0) == K_in,
                  "wvSplitKrc requires matching K and dense weight rows");
  STD_TORCH_CHECK(in_a.scalar_type() == in_b.scalar_type() &&
                      (in_a.scalar_type() == torch::headeronly::ScalarType::Half ||
                       in_a.scalar_type() == torch::headeronly::ScalarType::BFloat16),
                  "wvSplitKrc requires matching FP16/BF16 operands");
  const torch::stable::accelerator::DeviceGuard device_guard(
      in_a.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(on_gfx950() && props->warpSize == 64 &&
                      props->maxThreadsPerBlock >= 256,
                  "wvSplitKrc requires gfx950 wave64");
  const auto geometry = vllm::skinny_contract::rc_geometry(
      M_in, K_in, N_in, Kap_in, CuCount, props->maxGridSize[0]);
  STD_TORCH_CHECK(geometry.grid > 0,
                  "wvSplitKrc invalid dimensions, strides, grid or workspace");
  STD_TORCH_CHECK(vllm::skinny_contract::vector_width_ok(
                      K_in, Kap_in, K_in,
                      reinterpret_cast<uintptr_t>(in_a.const_data_ptr()),
                      reinterpret_cast<uintptr_t>(in_b.const_data_ptr()), 8),
                  "wvSplitKrc requires aligned vector operands");

  int64_t Bx_in = 1;
  int64_t By_in = 1;
  if (in_bias.has_value()) {
    STD_TORCH_CHECK(in_bias->is_cuda() && in_bias->device() == in_a.device() &&
                        in_bias->scalar_type() == in_a.scalar_type() &&
                        in_bias->is_contiguous() &&
                        (in_bias->dim() == 1 || in_bias->dim() == 2),
                    "wvSplitKrc requires contiguous matching vector/matrix bias");
    Bx_in = in_bias->size(in_bias->dim() - 1);
    By_in = in_bias->dim() == 2 ? in_bias->size(0) : 1;
    STD_TORCH_CHECK((Bx_in == 1 || Bx_in == M_in) &&
                        (By_in == 1 || By_in == N_in),
                    "wvSplitKrc bias must broadcast to the output");
  }

  auto out_c = torch::stable::empty({N_in, M_in}, in_a.scalar_type(),
                                    std::nullopt, in_a.device());
  const int N_p2 = geometry.n_p2;
  const int chunkk = geometry.chunkk;
  dim3 grid(geometry.grid);
  const cudaStream_t stream = get_current_cuda_stream(in_a.get_device_index());

  // Use the current allocator/stream (including its graph-private pool).
  // Stream handles do not establish independent graph lifetimes. Avoid
  // retaining globally shared capture slots or uncleared counters.
  auto partials = torch::stable::new_zeros(
      in_a, {geometry.partials}, torch::headeronly::ScalarType::Float);
  auto counters = torch::stable::new_zeros(
      in_a, {geometry.counters}, torch::headeronly::ScalarType::Int);
  float* glbl = partials.mutable_data_ptr<float>();
  int* cntr = counters.mutable_data_ptr<int>();

#define WVSPLITKrc(_N, _GrpsShrB, _CHUNKK)                                     \
  {                                                                            \
    dim3 block(64, 4);                                                         \
    if constexpr (_DTRMNSTC)                                                   \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 1>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
    else                                                                       \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 0>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
  }

  VLLM_STABLE_DISPATCH_HALF_TYPES(in_a.scalar_type(), "wvSplitKrc", [&] {
    using fptype = typename scalar<scalar_t>::type;
    const fptype* af4 = reinterpret_cast<const fptype*>(in_a.const_data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.const_data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->const_data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.mutable_data_ptr());

    switch (N_p2) {
      case 16:
        WVSPLITKrc(16, 1, 1) break;
      case 32:
        if (chunkk == 2) WVSPLITKrc(32, 2, 2) else WVSPLITKrc(32, 2, 1) break;
      case 64:
        if (chunkk == 2) WVSPLITKrc(64, 4, 2) else WVSPLITKrc(64, 4, 1) break;
      case 128:
        if (chunkk == 2) WVSPLITKrc(128, 4, 2) else WVSPLITKrc(128, 4, 1) break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  return out_c;
}
