#pragma once

#include <cassert>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include "quick_reduce_impl.cuh"
#include "quick_reduce_contract.h"

#define HIP_CHECK(err)                                                     \
  do {                                                                     \
    hipError_t err_ = (err);                                               \
    if (err_ != hipSuccess) {                                              \
      std::printf("HIP error %d at %s:%d. %s\n", err_, __FILE__, __LINE__, \
                  hipGetErrorString(err_));                                \
      throw std::runtime_error("HIP error");                               \
    }                                                                      \
  } while (0)

namespace quickreduce {
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

template <typename AllReduceKernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void
allreduce_prototype_twoshot(T const* A, T* B, uint32_t N, uint32_t num_blocks,
                            int rank, uint8_t** dbuffer_list,
                            uint32_t data_offset, uint32_t* d_flag_counters,
                            int64_t data_size_per_phase) {
  int block = blockIdx.x;
  int grid = gridDim.x;

  // Load this block's counter from device memory and advance it on-device,
  // so the color keeps changing across graph replays instead of being frozen.
  uint32_t flag_color = d_flag_counters[blockIdx.x];

  while (block < num_blocks) {
    AllReduceKernel::run(A, B, N, block, rank, dbuffer_list, data_offset,
                         flag_color, data_size_per_phase);
    block += grid;
    flag_color++;
  }
  // All threads compute the same final value; one writer per block is enough.
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    d_flag_counters[blockIdx.x] = flag_color;
  }
}

#define TWOSHOT_DISPATCH(__codec)                                           \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_bytes);             \
  } else if (world_size == 4) {                                             \
    using LineCodec = __codec<T, 4>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_bytes);             \
  } else if (world_size == 8) {                                             \
    using LineCodec = __codec<T, 8>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_bytes);             \
  }

// INT3 only retains good performance on TP2 (world_size == 2). On TP4/TP8
// the 3-bit codec's pack/unpack overhead outweighs the reduced communication
// volume, so INT3 is restricted to a TP2-only dispatch here.
#define TWOSHOT_DISPATCH_TP2_ONLY(__codec)                                  \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_bytes);             \
  } else {                                                                  \
    throw std::runtime_error(                                               \
        "INT3 quick all-reduce is only supported for world_size == 2 "      \
        "(TP2); use INT4/NONE for larger world sizes.");                    \
  }

enum QuickReduceQuantLevel {
  // Keep these ids in sync with Python QuickReduceRegime enum.
  F16 = 0,   // full-precision fp16/bf16 communication
  INT8 = 1,  // symmetric int8 + per-block scale
  INT6 = 2,  // symmetric int6 + per-block scale
  INT4 = 3,  // symmetric int4 + per-block scale
  INT3 = 4,  // symmetric int3 + per-block scale (TP2 only)
};

struct DeviceComms {
  int64_t kMaxProblemSize = kDefaultMaxMessageBytes;
  int64_t phase_bytes = 0;
  static int constexpr kMaxWorldSize = 8;

  bool initialized = false;
  bool handles_open = false;
  int device = -1;
  int world_size = 1;
  int rank = 0;

  uint32_t* d_flag_counters = nullptr;
  uint8_t* dbuffer = nullptr;
  uint8_t** dbuffer_list = nullptr;
  hipIpcMemHandle_t buffer_ipc_handle{};
  std::vector<uint8_t*> buffer_list;
  uint32_t data_offset = 0;

  DeviceComms() = default;
  DeviceComms(const DeviceComms&) = delete;
  DeviceComms& operator=(const DeviceComms&) = delete;
  ~DeviceComms() noexcept {
    try {
      destroy();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "QuickReduce cleanup failed: %s\n", e.what());
    }
  }

  void init(int world_size, int rank,
            std::optional<int64_t> max_problem_size = std::nullopt) {
    destroy();
    const int64_t bytes = max_problem_size.value_or(kDefaultMaxMessageBytes);
    const auto layout = buffer_layout(bytes, world_size, kTileSize, kMaxNumBlocks);
    if (!valid_world(world_size, rank) || !layout.total) {
      throw std::invalid_argument("Invalid QuickReduce rank or byte capacity");
    }
    HIP_CHECK(hipGetDevice(&device));
    this->world_size = world_size;
    this->rank = rank;
    kMaxProblemSize = bytes;
    phase_bytes = layout.phase;
    data_offset = layout.flags;
    buffer_list.assign(world_size, nullptr);

    // Full precision is the largest transmitted codec tile. Allocate one
    // slot per physical workgroup, not per logical input tile.
    HIP_CHECK(hipExtMallocWithFlags((void**)&dbuffer, layout.total,
                                    hipDeviceMallocUncached));
    HIP_CHECK(hipMemset(dbuffer, 0, data_offset));
    HIP_CHECK(hipMalloc(&d_flag_counters, kMaxNumBlocks * sizeof(uint32_t)));
    {
      std::vector<uint32_t> init_color(kMaxNumBlocks, 1u);
      HIP_CHECK(hipMemcpy(d_flag_counters, init_color.data(),
                          kMaxNumBlocks * sizeof(uint32_t),
                          hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipMalloc(&dbuffer_list, world_size * sizeof(uint8_t*)));
    HIP_CHECK(hipIpcGetMemHandle(&buffer_ipc_handle, dbuffer));
    initialized = true;
  }

  int get_world_size() const { return world_size; }
  int get_rank() const { return rank; }
  bool status() const { return initialized; }
  hipIpcMemHandle_t get_handle() const {
    if (!initialized) throw std::runtime_error("QuickReduce not initialized");
    return buffer_ipc_handle;
  }

  // The caller must quiesce collective work on every rank and retire graphs
  // before destruction. Synchronize the owning device before freeing buffers.
  void destroy() {
    if (device < 0) return;
    int previous = -1;
    HIP_CHECK(hipGetDevice(&previous));
    if (previous != device) HIP_CHECK(hipSetDevice(device));
    struct RestoreDevice {
      int previous;
      bool changed;
      ~RestoreDevice() {
        if (changed && hipSetDevice(previous) != hipSuccess) {
          std::fprintf(stderr, "QuickReduce could not restore HIP device\n");
        }
      }
    } restore{previous, previous != device};

    if (handles_open) HIP_CHECK(hipDeviceSynchronize());
    initialized = false;
    handles_open = false;
    hipError_t first_error = hipSuccess;
    auto remember = [&](hipError_t status) {
      if (first_error == hipSuccess && status != hipSuccess) first_error = status;
    };
    // buffer_list is the host copy. dbuffer_list itself resides on the GPU.
    for (size_t i = 0; i < buffer_list.size(); ++i) {
      if (i != static_cast<size_t>(rank) && buffer_list[i]) {
        remember(hipIpcCloseMemHandle(buffer_list[i]));
      }
    }
    buffer_list.clear();
    if (d_flag_counters) remember(hipFree(d_flag_counters));
    if (dbuffer_list) remember(hipFree(dbuffer_list));
    if (dbuffer) remember(hipFree(dbuffer));
    d_flag_counters = nullptr;
    dbuffer_list = nullptr;
    dbuffer = nullptr;
    device = -1;
    phase_bytes = 0;
    data_offset = 0;
    HIP_CHECK(first_error);
  }

  void open_ipc_handles(const std::vector<hipIpcMemHandle_t>& ipc_handles) {
    if (!initialized || handles_open ||
        ipc_handles.size() != static_cast<size_t>(world_size) ||
        std::any_of(buffer_list.begin(), buffer_list.end(),
                    [](uint8_t* ptr) { return ptr != nullptr; })) {
      throw std::invalid_argument("Invalid or repeated QuickReduce IPC setup");
    }
    // Record each successful mapping immediately so partial setup can be
    // cleaned up. The wrapper has selected this communicator's device.
    for (int i = 0; i < world_size; ++i) {
      if (i == rank) {
        buffer_list[i] = dbuffer;
      } else {
        HIP_CHECK(hipIpcOpenMemHandle((void**)&buffer_list[i], ipc_handles[i],
                                      hipIpcMemLazyEnablePeerAccess));
      }
    }
    HIP_CHECK(hipMemcpy(dbuffer_list, buffer_list.data(),
                        world_size * sizeof(uint8_t*), hipMemcpyHostToDevice));
    handles_open = true;
  }

  template <typename T, bool cast_bf2half>
  void allreduce(T const* A, T* B, uint32_t N, int quant_level,
                 hipStream_t stream) {
    if (!initialized || !handles_open || !valid_world(world_size, rank) ||
        !valid_quant(quant_level, world_size) ||
        !message_fits(N, sizeof(T), kMaxProblemSize)) {
      throw std::invalid_argument("Invalid QuickReduce state, codec or message size");
    }

    // Configuration.
    uint32_t msg_size = N * sizeof(T);
    uint32_t num_blocks = divceil(msg_size, kTileSize);
    uint32_t grid = min(kMaxNumBlocks, num_blocks);
    auto quant_level_ = static_cast<QuickReduceQuantLevel>(quant_level);
    switch (quant_level_) {
      case QuickReduceQuantLevel::INT8:
        TWOSHOT_DISPATCH(CodecQ8)
        break;
      case QuickReduceQuantLevel::INT6:
        TWOSHOT_DISPATCH(CodecQ6)
        break;
      case QuickReduceQuantLevel::INT4:
        TWOSHOT_DISPATCH(CodecQ4)
        break;
      case QuickReduceQuantLevel::INT3:
        TWOSHOT_DISPATCH_TP2_ONLY(CodecQ3)
        break;
      case QuickReduceQuantLevel::F16:
        TWOSHOT_DISPATCH(CodecFP)
        break;
      default:
        throw std::invalid_argument("Invalid QuickReduce codec");
    }
    HIP_CHECK(cudaGetLastError());
  }
};

}  // namespace quickreduce