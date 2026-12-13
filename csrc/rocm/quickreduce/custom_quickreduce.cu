#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cstring>
#include <memory>

#ifdef USE_ROCM

  #include "rocm/quickreduce/quick_reduce.h"

quickreduce::fptr_t init_custom_qr(int64_t rank, int64_t world_size,
                                   std::optional<int64_t> qr_max_size) {
  if (!quickreduce::valid_world(world_size, rank))
    throw std::invalid_argument("Invalid QuickReduce rank or world size");
  auto fa = std::make_unique<quickreduce::DeviceComms>();
  fa->init(world_size, rank, qr_max_size);
  return reinterpret_cast<quickreduce::fptr_t>(fa.release());
}

void qr_destroy(quickreduce::fptr_t _fa) {
  if (_fa) {
    std::unique_ptr<quickreduce::DeviceComms> fa(
        reinterpret_cast<quickreduce::DeviceComms*>(_fa));
    fa->destroy();
  }
}

torch::stable::Tensor qr_get_handle(quickreduce::fptr_t _fa) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  STD_TORCH_CHECK(fa && fa->status(), "QuickReduce not initialized");
  hipIpcMemHandle_t handle = fa->get_handle();
  auto data_handle = torch::stable::empty(
      {static_cast<int64_t>(sizeof(hipIpcMemHandle_t))},
      torch::headeronly::ScalarType::Byte, std::nullopt,
      torch::stable::Device(torch::stable::DeviceType::CPU));
  std::memcpy(data_handle.mutable_data_ptr(), &handle,
              sizeof(hipIpcMemHandle_t));
  return data_handle;
}

void qr_open_handles(quickreduce::fptr_t _fa,
                     const std::vector<torch::stable::Tensor>& handles) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  STD_TORCH_CHECK(fa && fa->status() &&
                      handles.size() == static_cast<size_t>(fa->get_world_size()),
                  "Invalid QuickReduce IPC handle count or state");
  const torch::stable::accelerator::DeviceGuard device_guard(fa->device);
  std::vector<hipIpcMemHandle_t> ipc_handles;
  ipc_handles.reserve(handles.size());
  for (auto& handle : handles) {
    STD_TORCH_CHECK(handle.device() == torch::stable::Device(torch::stable::DeviceType::CPU) &&
                        handle.scalar_type() == torch::headeronly::ScalarType::Byte &&
                        handle.dim() == 1 && handle.is_contiguous() &&
                        handle.numel() == sizeof(hipIpcMemHandle_t),
                    "QuickReduce IPC handle must be a contiguous CPU byte vector");
    hipIpcMemHandle_t ipc_handle;
    std::memcpy(&ipc_handle, handle.const_data_ptr(),
                sizeof(hipIpcMemHandle_t));
    ipc_handles.push_back(ipc_handle);
  }
  fa->open_ipc_handles(ipc_handles);
}

void qr_all_reduce(quickreduce::fptr_t _fa, torch::stable::Tensor& inp,
                   torch::stable::Tensor& out, int64_t quant_level,
                   bool cast_bf2half) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  STD_TORCH_CHECK(fa && fa->status() && fa->handles_open,
                  "QuickReduce IPC setup is incomplete");
  STD_TORCH_CHECK(inp.is_cuda() && out.is_cuda() &&
                      inp.device() == out.device() &&
                      inp.get_device_index() == fa->device &&
                      inp.is_contiguous() && out.is_contiguous(),
                  "QuickReduce requires contiguous tensors on its owning GPU");
  STD_TORCH_CHECK(quickreduce::valid_quant(quant_level, fa->get_world_size()),
                  "Invalid QuickReduce codec for world size");
  const torch::stable::accelerator::DeviceGuard device_guard(fa->device);
  auto stream = get_current_cuda_stream(fa->device);

  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type(),
                  "inp and out must have the same dtype, got ",
                  inp.scalar_type(), " and ", out.scalar_type());
  STD_TORCH_CHECK(inp.numel() == out.numel(),
                  "inp and out must have the same number of elements, got ",
                  inp.numel(), " and ", out.numel());
  STD_TORCH_CHECK(inp.dim() == out.dim(), "QuickReduce shape mismatch");
  for (int64_t i = 0; i < inp.dim(); ++i) {
    STD_TORCH_CHECK(inp.size(i) == out.size(i), "QuickReduce shape mismatch");
  }
  STD_TORCH_CHECK(quickreduce::message_fits(inp.numel(), inp.element_size(),
                                           fa->kMaxProblemSize),
                  "QuickReduce exceeds byte capacity or is not 16-byte sized");
  STD_TORCH_CHECK(quickreduce::disjoint_aligned(
                      reinterpret_cast<uintptr_t>(inp.const_data_ptr()),
                      reinterpret_cast<uintptr_t>(out.mutable_data_ptr()),
                      inp.numel() * inp.element_size()),
                  "QuickReduce requires disjoint 16-byte aligned tensors");
  if (out.scalar_type() == torch::headeronly::ScalarType::Half) {
    fa->allreduce<half, false>(
        reinterpret_cast<const half*>(inp.const_data_ptr()),
        reinterpret_cast<half*>(out.mutable_data_ptr()), out.numel(),
        quant_level, stream);
  } else if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    if (cast_bf2half) {
      fa->allreduce<half, true>(
          reinterpret_cast<const half*>(inp.const_data_ptr()),
          reinterpret_cast<half*>(out.mutable_data_ptr()), out.numel(),
          quant_level, stream);
    } else {
      fa->allreduce<quickreduce::nv_bfloat16, false>(
          reinterpret_cast<const quickreduce::nv_bfloat16*>(
              inp.const_data_ptr()),
          reinterpret_cast<quickreduce::nv_bfloat16*>(out.mutable_data_ptr()),
          out.numel(), quant_level, stream);
    }
  } else {
    throw std::runtime_error(
        "quick allreduce only supports float16 and bfloat16");
  }
}

int64_t qr_max_size() {
  // The default is 2GB (2,147,483,648 bytes)
  return quickreduce::kDefaultMaxMessageBytes;
}

  #define INSTANTIATE_FOR_WORLDSIZE(T, Codec, cast_bf2half)       \
    template struct quickreduce::AllReduceTwoshot<T, Codec<T, 2>, \
                                                  cast_bf2half>;  \
    template struct quickreduce::AllReduceTwoshot<T, Codec<T, 4>, \
                                                  cast_bf2half>;  \
    template struct quickreduce::AllReduceTwoshot<T, Codec<T, 8>, cast_bf2half>;

  // INT3 (CodecQ3) is restricted to TP2 only, so we only instantiate the
  // world_size == 2 kernel for it.
  #define INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(T, Codec, cast_bf2half) \
    template struct quickreduce::AllReduceTwoshot<T, Codec<T, 2>, cast_bf2half>;

INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecFP, false)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ4, false)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ6, false)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ8, false)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(quickreduce::nv_bfloat16,
                                   quickreduce::CodecQ3, false)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecFP, true)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ4, true)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ6, true)
INSTANTIATE_FOR_WORLDSIZE(quickreduce::nv_bfloat16, quickreduce::CodecQ8, true)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(quickreduce::nv_bfloat16,
                                   quickreduce::CodecQ3, true)

INSTANTIATE_FOR_WORLDSIZE(half, quickreduce::CodecFP, false)
INSTANTIATE_FOR_WORLDSIZE(half, quickreduce::CodecQ4, false)
INSTANTIATE_FOR_WORLDSIZE(half, quickreduce::CodecQ6, false)
INSTANTIATE_FOR_WORLDSIZE(half, quickreduce::CodecQ8, false)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(half, quickreduce::CodecQ3, false)

#endif  // USE_ROCM