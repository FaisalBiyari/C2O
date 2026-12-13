// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitKQ skinny GEMM; kernels in skinny_gemms.cuh.
#include <stdexcept>
#include <string>

#include "skinny_gemms.cuh"
#include "skinny_gemms_quant_contract.h"

#include "quantization/w8a8/fp8/common.cuh"  // is_fp8_ocp()

void wvSplitKQ(const torch::stable::Tensor& in_b,
               const torch::stable::Tensor& in_a,
               const std::optional<torch::stable::Tensor>& in_bias,
               torch::stable::Tensor& out_c,
               const torch::stable::Tensor& scale_a,
               const torch::stable::Tensor& scale_b, const int64_t CuCount) {
  using namespace vllm::skinny_contract;
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() && out_c.is_cuda() &&
                      in_a.device() == in_b.device() &&
                      in_a.device() == out_c.device(),
                  "wvSplitKQ operands must share a CUDA/HIP device");
  STD_TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2 && out_c.dim() == 2,
                  "wvSplitKQ operands must be matrices");
  const torch::stable::accelerator::DeviceGuard device_guard(
      in_a.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(fp8_arch(props->gcnArchName),
                  "wvSplitKQ unsupported device architecture");
  const auto kFp8Type = is_fp8_ocp() ? ScalarType::Float8_e4m3fn
                                    : ScalarType::Float8_e4m3fnuz;
  STD_TORCH_CHECK(in_a.scalar_type() == kFp8Type &&
                      in_b.scalar_type() == kFp8Type,
                  "wvSplitKQ requires matching device FP8 dtype");
  STD_TORCH_CHECK(out_c.scalar_type() == ScalarType::Half ||
                      out_c.scalar_type() == ScalarType::BFloat16,
                  "wvSplitKQ output must be FP16/BF16");
  const int64_t M_in = in_b.size(0), K_in = in_b.size(1);
  const int64_t N_in = in_a.size(0);
  const int64_t Kap_in = in_a.stride(0), Kbp_in = in_b.stride(0);
  STD_TORCH_CHECK(in_a.size(1) == K_in && in_a.stride(1) == 1 &&
                      in_b.stride(1) == 1 && K_in % 16 == 0 &&
                      Kap_in % 16 == 0 && Kbp_in % 16 == 0 &&
                      quant_geometry(M_in, K_in, N_in, K_in, Kbp_in,
                                     Kap_in, CuCount, props->maxGridSize[0], 4),
                  "wvSplitKQ invalid shape, stride or grid");
  STD_TORCH_CHECK(out_c.size(0) == N_in && out_c.size(1) == M_in &&
                      out_c.is_contiguous(),
                  "wvSplitKQ output must be dense [N,M]");
  const int wave = on_gfx12() || on_gfx117x() ? 32 : 64;
  STD_TORCH_CHECK(props->warpSize == wave &&
                      props->maxThreadsPerBlock >= wave * 16,
                  "wvSplitKQ unsupported workgroup geometry");
  const auto a_addr = reinterpret_cast<uintptr_t>(in_a.const_data_ptr());
  const auto b_addr = reinterpret_cast<uintptr_t>(in_b.const_data_ptr());
  const auto c_addr = reinterpret_cast<uintptr_t>(out_c.const_data_ptr());
  const uint64_t out_bytes = N_in * M_in * 2;
  STD_TORCH_CHECK(aligned_address(a_addr, 16) && aligned_address(b_addr, 16) &&
                      aligned_address(c_addr, 2),
                  "wvSplitKQ unaligned operand");
  STD_TORCH_CHECK(disjoint_bytes(c_addr, out_bytes, a_addr,
                                  (N_in - 1) * Kap_in + K_in) &&
                      disjoint_bytes(c_addr, out_bytes, b_addr,
                                     (M_in - 1) * Kbp_in + K_in),
                  "wvSplitKQ output overlaps an input");
  for (const auto* scale : {&scale_a, &scale_b}) {
    STD_TORCH_CHECK(scale->is_cuda() && scale->device() == in_a.device() &&
                        scale->scalar_type() == ScalarType::Float &&
                        scale->numel() == 1 && scale->is_contiguous(),
                    "wvSplitKQ requires one FP32 scale per operand");
    const auto addr = reinterpret_cast<uintptr_t>(scale->const_data_ptr());
    STD_TORCH_CHECK(aligned_address(addr, 4) &&
                        disjoint_bytes(c_addr, out_bytes, addr, 4),
                    "wvSplitKQ invalid scale address or output alias");
  }
  int64_t Bx_in = 1, By_in = 1;
  if (in_bias.has_value()) {
    STD_TORCH_CHECK(in_bias->is_cuda() && in_bias->device() == out_c.device() &&
                        in_bias->scalar_type() == out_c.scalar_type() &&
                        in_bias->is_contiguous() &&
                        (in_bias->dim() == 1 || in_bias->dim() == 2),
                    "wvSplitKQ invalid bias layout/device/dtype");
    Bx_in = in_bias->size(in_bias->dim() - 1);
    By_in = in_bias->dim() == 2 ? in_bias->size(0) : 1;
    STD_TORCH_CHECK((Bx_in == 1 || Bx_in == M_in) &&
                        (By_in == 1 || By_in == N_in),
                    "wvSplitKQ bias must broadcast to [N,M]");
    const auto addr = reinterpret_cast<uintptr_t>(in_bias->const_data_ptr());
    STD_TORCH_CHECK(aligned_address(addr, 2) &&
                        disjoint_bytes(c_addr, out_bytes, addr, Bx_in * By_in * 2),
                    "wvSplitKQ invalid bias address or output alias");
  }
  dim3 grid(CuCount);
  const cudaStream_t stream = get_current_cuda_stream(in_a.get_device_index());
  const int max_lds_len = get_lds_size();

#define WVSPLITKQ_IMPL(_THRDS, _WvPrGrp, _YTILEs, _YTILEm, _UNRLs, _UNRLm, _N) \
  {                                                                            \
    dim3 block(_THRDS, _WvPrGrp);                                              \
    if ((Kap_in * N_in <= max_lds_len) && (M_in % _YTILEs == 0)) {             \
      int __wvPrGrp = min(_WvPrGrp, mindiv(M_in, CuCount * _YTILEs, 16));      \
      wvSplitKQ_hf_sml_<fptype, fp8_t, _THRDS, _YTILEs, _WvPrGrp, 16, _UNRLs,  \
                        _N><<<grid, block, 0, stream>>>(                       \
          K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, b_ptr, a_ptr, bias_ptr,    \
          c_ptr, s_a, s_b, __wvPrGrp, CuCount);                                \
    } else {                                                                   \
      int __wvPrGrp = min(_WvPrGrp, mindiv(M_in, CuCount * _YTILEm, 16));      \
      wvSplitKQ_hf_<fptype, fp8_t, _THRDS, _YTILEm, _WvPrGrp, 16, _UNRLm, _N>  \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,      \
                                       By_in, b_ptr, a_ptr, bias_ptr, c_ptr,   \
                                       s_a, s_b, __wvPrGrp, CuCount);          \
    }                                                                          \
  }

#define WVSPLITKQ(_WvPrGrp, _YTILEs, _YTILEm, _UNRLs, _UNRLm, _N)      \
  if (on_gfx12() || on_gfx117x())                                      \
    WVSPLITKQ_IMPL(32, _WvPrGrp, _YTILEs, _YTILEm, _UNRLs, _UNRLm, _N) \
  else                                                                 \
    WVSPLITKQ_IMPL(64, _WvPrGrp, _YTILEs, _YTILEm, _UNRLs, _UNRLm, _N)

  VLLM_STABLE_DISPATCH_HALF_TYPES(out_c.scalar_type(), "wvSplitKQ", [&] {
    using fptype = typename scalar<scalar_t>::type;
    auto c_ptr = reinterpret_cast<fptype*>(out_c.mutable_data_ptr());
    auto s_a = scale_a.const_data_ptr<float>();
    auto s_b = scale_b.const_data_ptr<float>();
    VLLM_STABLE_DISPATCH_FP8_TYPES(in_a.scalar_type(), "wvSplitKQ", [&] {
      auto a_ptr = in_a.const_data_ptr<fp8_t>();
      auto b_ptr = in_b.const_data_ptr<fp8_t>();
      auto bias_ptr =
          (in_bias.has_value() && in_bias->numel() > 0)
              ? reinterpret_cast<const fptype*>(in_bias->const_data_ptr())
              : nullptr;
      switch (N_in) {
        case 1:
          WVSPLITKQ(16, 2, 2, 2, 2, 1)
          break;
        case 2:
          WVSPLITKQ(16, 2, 2, 2, 2, 2)
          break;
        case 3:
          WVSPLITKQ(16, 2, 2, 1, 1, 3)
          break;
        case 4:
          WVSPLITKQ(16, 2, 2, 1, 1, 4)
          break;
        default:
          throw std::runtime_error(
              "Unsupported N value: " + std::to_string(M_in) + "," +
              std::to_string(K_in) + "," + std::to_string(N_in));
      }
    });
  });
}
