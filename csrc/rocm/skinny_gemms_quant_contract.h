// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string_view>

namespace vllm::skinny_contract {

constexpr int64_t quant_index_limit = std::numeric_limits<int32_t>::max();

inline bool quant_extent_fits(int64_t rows, int64_t cols, int64_t stride) {
  return rows > 0 && cols > 0 && stride >= cols &&
         stride <= quant_index_limit && rows <= quant_index_limit / stride;
}

// Weight rows are expressed in their actual indexing unit (bytes for the
// packed/FP8 operators, half elements for SWMMAC). Avoid products until
// bounds are established; leave room for tile rounding and persistent steps.
inline bool quant_geometry(int64_t m, int64_t k, int64_t n,
                           int64_t weight_width, int64_t weight_stride,
                           int64_t activation_stride, int64_t cu_count,
                           int64_t max_grid, int64_t max_n) {
  return n > 0 && n <= max_n && k > 0 && k <= quant_index_limit - 8192 &&
         cu_count > 0 && cu_count <= max_grid &&
         cu_count <= quant_index_limit / 256 &&
         quant_extent_fits(m, weight_width, weight_stride) &&
         quant_extent_fits(n, k, activation_stride) &&
         quant_extent_fits(n, m, m) &&
         m <= quant_index_limit - cu_count * 128 - 64;
}

inline bool aligned_address(uintptr_t addr, uintptr_t alignment) {
  return addr != 0 && alignment != 0 && addr % alignment == 0;
}

inline bool disjoint_bytes(uintptr_t a, uint64_t as, uintptr_t b, uint64_t bs) {
  // Subtraction avoids forming an overflowing end pointer.
  if (!a || !b || !as || !bs ||
      as > std::numeric_limits<uintptr_t>::max() - a ||
      bs > std::numeric_limits<uintptr_t>::max() - b) return false;
  return a < b ? as <= b - a : bs <= a - b;
}

inline bool fp8_arch(std::string_view arch) {
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx942" || arch == "gfx950" || arch == "gfx1170" ||
         arch == "gfx1171" || arch == "gfx1200" || arch == "gfx1201";
}

inline bool rdna_arch(std::string_view arch) {
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1102" ||
         arch == "gfx1103" || arch == "gfx1150" || arch == "gfx1151" ||
         arch == "gfx1152" || arch == "gfx1153" || arch == "gfx1170" ||
         arch == "gfx1171" || arch == "gfx1200" || arch == "gfx1201";
}

inline bool swmmac_arch(std::string_view arch) {
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx1200" || arch == "gfx1201";
}

}  // namespace vllm::skinny_contract
