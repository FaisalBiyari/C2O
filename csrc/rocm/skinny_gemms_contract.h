// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace vllm::skinny_contract {

constexpr int64_t index_limit = std::numeric_limits<int32_t>::max();

// All operands are half-width elements. Bound products before multiplying,
// since the public tensor sizes and strides themselves are int64_t.
inline bool extent_fits(int64_t rows, int64_t cols, int64_t stride) {
  return rows > 0 && cols > 0 && stride >= cols &&
         stride <= index_limit && rows <= index_limit / stride;
}

inline bool wv_geometry(int64_t m, int64_t k, int64_t n,
                        int64_t weight_stride, int64_t activation_stride,
                        int64_t cu_count, int64_t max_grid) {
  if (n < 1 || n > 5 || k <= 0 || k % 8 != 0 ||
      activation_stride != k || weight_stride % 8 != 0 ||
      cu_count <= 0 || cu_count > max_grid ||
      cu_count > index_limit / 128) {
    return false;
  }
  // Kernels use int32 dimensions, row offsets and persistent grid strides.
  // The additional margin bounds mindiv's rounded numerator and tile tails.
  return extent_fits(m, k, weight_stride) &&
         extent_fits(n, k, activation_stride) && extent_fits(n, m, m) &&
         m <= index_limit - cu_count * 64 && k <= index_limit - 2048;
}

inline bool vector_width_ok(int64_t k, int64_t weight_stride,
                            int64_t activation_stride, uintptr_t weight,
                            uintptr_t activation, int64_t chunk) {
  if (chunk != 8 && chunk != 16) return false;
  const auto alignment = static_cast<uintptr_t>(chunk * 2);
  return k % chunk == 0 && weight_stride % chunk == 0 &&
         activation_stride % chunk == 0 && weight != 0 && activation != 0 &&
         weight % alignment == 0 && activation % alignment == 0;
}

// Return zero for a geometry that the LLMM1 kernel cannot safely reduce.
inline int llmm1_threads(int64_t m, int64_t k, int64_t n,
                         int64_t rows_per_block, int64_t warp,
                         int64_t max_threads, int64_t max_grid) {
  if ((rows_per_block != 2 && rows_per_block != 4 && rows_per_block != 8 &&
       rows_per_block != 16) || (warp != 32 && warp != 64) || n != 1 ||
      k <= 0 || k % 8 != 0 || !extent_fits(m, k, k) ||
      m % rows_per_block != 0 || m / rows_per_block > max_grid) {
    return 0;
  }
  const int64_t threads = std::max(rows_per_block * 16, k / 8);
  const int64_t rounded = ((threads + warp - 1) / warp) * warp;
  // The final quarter-wave reduction indexes at most 16 partial waves.
  if (rounded > max_threads || rounded > 16 * warp) return 0;
  return static_cast<int>(rounded);
}

// Deterministic gfx950 reduction-counting launch. Preserve the old
// conservative CU admission policy, but launch only the useful groups.
struct RcGeometry {
  int n_p2 = 0;
  int chunkk = 0;
  int grid = 0;
  int64_t partials = 0;
  int64_t counters = 0;
};

inline RcGeometry rc_geometry(int64_t m, int64_t k, int64_t n,
                              int64_t activation_stride, int64_t cu_count,
                              int64_t max_grid) {
  if (n < 9 || n > 128 || m <= 0 || m % 16 || k <= 0 || k % 8 ||
      k > index_limit - 2048 || activation_stride % 8 ||
      cu_count <= 0 || cu_count > max_grid || cu_count > index_limit / 128 ||
      !extent_fits(n, k, activation_stride) || !extent_fits(m, k, k) ||
      !extent_fits(n, m, m)) {
    return {};
  }
  int n_p2 = 16;
  while (n_p2 < n) n_p2 *= 2;
  if (!extent_fits(n_p2, k, activation_stride)) return {};
  const int64_t groups = std::min(n_p2 / 16, 4);
  const int64_t base_cus = ((m + 63) / 64) * ((k + 511) / 512) * groups;
  if (base_cus > cu_count) return {};
  const int chunkk = n_p2 != 16 && base_cus * 2 <= cu_count &&
                     (k + 255) / 256 <= 11 ? 2 : 1;
  const int64_t shard = 512 / chunkk;
  const int64_t shards = (k + shard - 1) / shard;
  const int64_t tile = 64 / groups;
  const int64_t grid = ((m + tile - 1) / tile) * shards;
  constexpr int64_t cap = 128 * 1024 * 12;
  const int64_t stripe = n_p2 * m;
  if (grid > cu_count || stripe > cap / shards) return {};
  return {n_p2, chunkk, static_cast<int>(grid), stripe * shards, stripe / 4};
}

}  // namespace vllm::skinny_contract
