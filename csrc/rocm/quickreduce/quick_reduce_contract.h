// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace quickreduce {

constexpr int64_t kDefaultMaxMessageBytes = int64_t{1} << 31;

inline bool valid_world(int64_t world, int64_t rank) {
  return (world == 2 || world == 4 || world == 8) && rank >= 0 && rank < world;
}

inline bool valid_quant(int64_t quant, int64_t world) {
  return quant >= 0 && quant <= 4 && (quant != 4 || world == 2);
}

struct BufferLayout {
  uint32_t flags = 0;
  int64_t phase = 0;
  int64_t total = 0;
};

inline BufferLayout buffer_layout(int64_t bytes, int64_t world,
                                  int64_t tile, int64_t max_blocks) {
  if (!valid_world(world, 0) || bytes < 16 ||
      bytes > kDefaultMaxMessageBytes || tile < 16 || tile % 16 ||
      tile > kDefaultMaxMessageBytes || max_blocks <= 0 ||
      max_blocks > std::numeric_limits<int32_t>::max()) {
    return {};
  }
  // Kernels use blockIdx.x, not the logical tile index, for IPC slots.
  const int64_t slots = std::min(max_blocks, (bytes - 1) / tile + 1);
  const int64_t phase = slots * tile;
  const int64_t flags = 2 * world * max_blocks * int64_t{sizeof(uint32_t)};
  // Existing kernel phase offsets are uint32_t. Bound the complete region.
  if (flags + 2 * phase > std::numeric_limits<uint32_t>::max()) return {};
  return {static_cast<uint32_t>(flags), phase, flags + 2 * phase};
}

inline bool message_fits(int64_t elements, int64_t element_bytes,
                         int64_t max_bytes) {
  return element_bytes == 2 && elements > 0 && elements % 8 == 0 &&
         max_bytes >= 16 && max_bytes <= kDefaultMaxMessageBytes &&
         elements <= max_bytes / element_bytes;
}

inline bool disjoint_aligned(uintptr_t input, uintptr_t output, int64_t bytes) {
  if (!input || !output || input % 16 || output % 16 || bytes <= 0) {
    return false;
  }
  const uintptr_t length = static_cast<uintptr_t>(bytes);
  if (length > std::numeric_limits<uintptr_t>::max() - input ||
      length > std::numeric_limits<uintptr_t>::max() - output) {
    return false;
  }
  return input < output ? output - input >= length : input - output >= length;
}

}  // namespace quickreduce
