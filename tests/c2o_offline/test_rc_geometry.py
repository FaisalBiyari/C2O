# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only arithmetic and source-order regression for reduction counting."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc/rocm"


class ReductionCountingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
    def test_geometry_and_workspace_under_ubsan(self):
        source = r'''
#include "skinny_gemms_contract.h"
#include <cassert>
#include <cstdint>
using namespace vllm::skinny_contract;
int main() {
  auto a = rc_geometry(144, 2888, 13, 2888, 256, 2147483647);
  assert(a.n_p2 == 16 && a.chunkk == 1 && a.grid == 18);
  assert(a.partials == 16 * 144 * 6 && a.counters == 16 * 144 / 4);
  auto b = rc_geometry(144, 2048, 17, 2080, 256, 2147483647);
  assert(b.n_p2 == 32 && b.chunkk == 2 && b.grid == 40);
  assert(b.partials == 32 * 144 * 8 && b.counters == 32 * 144 / 4);
  assert(!rc_geometry(144, 2048, 8, 2048, 256, 256).grid);
  assert(!rc_geometry(145, 2048, 16, 2048, 256, 256).grid);
  assert(!rc_geometry(144, 2049, 16, 2049, 256, 256).grid);
  assert(!rc_geometry(144, 2048, 16, 2040, 256, 256).grid);
  assert(!rc_geometry(144, 2048, 16, 2050, 256, 256).grid);
  assert(!rc_geometry(144, 2048, 16, 2048, 0, 256).grid);
  assert(!rc_geometry(144, 2048, 16, 2048, 256, 255).grid);
  assert(!rc_geometry(144, 2048, 16, 2048, 8, 256).grid);
  assert(!rc_geometry(INT64_MAX, 2048, 16, 2048, 256, 256).grid);
  assert(!rc_geometry(144, INT64_MAX, 16, INT64_MAX, 256, 256).grid);
  assert(!rc_geometry(144, 2048, 16, INT64_MAX, 256, 256).grid);
  assert(!rc_geometry(16384, 4096, 128, 4096, 100000, 100000).grid);
  // Enumerate valid partial/counter offsets for fragmented workgroups,
  // padded activation buckets, both shard sizes and representative grids.
  for (int n : {9, 16, 17, 32, 33, 64, 65, 128}) {
    for (int m : {16, 32, 64, 144, 272, 640}) {
      for (int k : {8, 512, 520, 2048, 2816, 2888, 8192}) {
        auto g = rc_geometry(m, k, n, k + 16, 256, 256);
        if (!g.grid) continue;
        const int groups = std::min(g.n_p2 / 16, 4);
        const int tile = 64 / groups;
        const int padded_m = ((m + tile - 1) / tile) * tile;
        const int shards = (k + 512 / g.chunkk - 1) / (512 / g.chunkk);
        assert(g.grid == padded_m / tile * shards);
        for (int block = 0; block < g.grid; ++block) {
          int m0 = block * tile;
          for (int wave = 0; wave < 4; ++wave) {
            int base = (m0 + wave / groups * 16) % padded_m;
            for (int lane = 0; lane < 64; ++lane) {
              int row = base + lane % 16;
              if (row >= m) continue;
              int ni = lane / 16 * 4 + (g.n_p2 / groups) * (wave % groups);
              int counter = row + m * ni / 4;
              assert(counter >= 0 && counter < g.counters);
              for (int nt = 0; nt < g.n_p2 / 16 / groups; ++nt) {
                int gn = (nt * 16 + (g.n_p2 / groups) * (wave % groups)) / 4;
                int addr = (base * 4 + lane) * 4 + m * gn * 4 + m * g.n_p2 * (m0 / padded_m);
                assert(addr >= 0 && addr + 3 < g.partials);
              }
            }
          }
        }
      }
    }
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            code = Path(directory) / "geometry.cc"
            binary = Path(directory) / "geometry"
            code.write_text(source)
            subprocess.run([
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-I", str(ROOT), str(code), "-o", str(binary),
            ], check=True, timeout=30)
            subprocess.run([str(binary)], check=True, timeout=15)

    def test_fragmented_wave_barrier_and_workspace_lifetime(self):
        kernel = (ROOT / "skinny_gemms.cuh").read_text()
        start = kernel.index("int my_cntr = -1;")
        end = kernel.index("flt4 vals[N / NTILE / GrpsShrB]", start)
        region = kernel[start:end]
        self.assertIn("my_cntr = atomicAdd(&cntr[adr_], 1);\n  }", region)
        self.assertIn("if (DTRMNSTC) __syncthreads();\n  if (m + (threadIdx.x % 16) < M)", region)
        launcher = (ROOT / "skinny_gemms_wvsplitkrc.cu").read_text()
        self.assertNotIn("static std::map", launcher)
        self.assertNotIn("cudaStreamSynchronize", launcher)
        self.assertIn("{geometry.partials}", launcher)
        self.assertIn("{geometry.counters}", launcher)
        self.assertLess(launcher.index("DeviceGuard device_guard("), launcher.index("on_gfx950()"))
        self.assertLess(launcher.index("rc_geometry("), launcher.index("torch::stable::empty("))


if __name__ == "__main__":
    unittest.main()
