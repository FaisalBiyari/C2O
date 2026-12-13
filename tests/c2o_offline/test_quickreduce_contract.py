# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the independent QuickReduce host geometry contract under UBSan."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc/rocm/quickreduce"


@unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
class QuickReduceContractTests(unittest.TestCase):
    def test_byte_limits_and_physical_grid_layout(self):
        code = r'''
#include "quick_reduce_contract.h"
#include <cassert>
using namespace quickreduce;
int main() {
  constexpr int tile = 32768, blocks = 1216;
  auto tiny = buffer_layout(16, 2, tile, blocks);
  auto tail = buffer_layout(tile + 16, 4, tile, blocks);
  auto full = buffer_layout(kDefaultMaxMessageBytes, 8, tile, blocks);
  assert(tiny.phase == tile && tail.phase == 2 * tile);
  assert(full.phase == blocks * tile);
  assert(full.flags == 2 * 8 * blocks * 4);
  assert(full.total == full.flags + 2 * full.phase);
  assert(full.total < 81 * 1024 * 1024);
  // Different instances must not inherit the first capacity.
  assert(buffer_layout(16, 2, tile, blocks).phase == tile);
  assert(buffer_layout(64 * 1024 * 1024, 2, tile, blocks).phase == full.phase);
  for (int world : {2, 4, 8}) {
    for (int64_t bytes : {int64_t{16}, int64_t{32768}, int64_t{32784},
                          int64_t{67108864}, kDefaultMaxMessageBytes}) {
      auto layout = buffer_layout(bytes, world, tile, blocks);
      assert(layout.flags % 16 == 0 && layout.phase % 16 == 0);
      auto grid = std::min<int64_t>(blocks, (bytes - 1) / tile + 1);
      for (int64_t block = 0; block < grid; ++block) {
        // Current full/quantized codecs transmit at most one full tile.
        for (int transmitted : {32768, 17408, 13312, 9216, 7168}) {
          int64_t first = layout.flags + block * transmitted;
          int64_t second = first + layout.phase;
          assert(first + transmitted <= layout.flags + layout.phase);
          assert(second + transmitted <= layout.total);
        }
      }
    }
  }
  assert(!buffer_layout(0, 2, tile, blocks).total);
  assert(!buffer_layout(15, 2, tile, blocks).total);
  assert(!buffer_layout(kDefaultMaxMessageBytes + 1, 2, tile, blocks).total);
  assert(!buffer_layout(INT64_MAX, 2, tile, blocks).total);
  assert(!buffer_layout(16, 6, tile, blocks).total);
  assert(!buffer_layout(16, 2, 15, blocks).total);
  assert(!buffer_layout(16, 2, tile, INT64_MAX).total);
  assert(!buffer_layout(kDefaultMaxMessageBytes, 8, kDefaultMaxMessageBytes, blocks).total);
  assert(message_fits(8, 2, 16));
  assert(!message_fits(16, 2, 16));
  assert(!message_fits(0, 2, 16));
  assert(!message_fits(9, 2, 32));
  assert(!message_fits(8, 4, 32));
  assert(!message_fits(INT64_MAX, 2, kDefaultMaxMessageBytes));
  assert(message_fits(kDefaultMaxMessageBytes / 2, 2, kDefaultMaxMessageBytes));
  assert(valid_world(8, 7) && !valid_world(8, 8) && !valid_world(0, 0));
  assert(valid_quant(4, 2) && !valid_quant(4, 8));
  assert(!valid_quant(-1, 2) && !valid_quant(INT64_MAX, 2));
  assert(disjoint_aligned(4096, 4112, 16));
  assert(disjoint_aligned(4112, 4096, 16));
  assert(!disjoint_aligned(4096, 4096, 16));
  assert(!disjoint_aligned(4096, 4112, 32));
  assert(!disjoint_aligned(4097, 8192, 16));
  assert(!disjoint_aligned(UINTPTR_MAX - 15, 4096, 32));
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "contract.cc"
            binary = Path(tmp) / "contract"
            source.write_text(code)
            subprocess.run([
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-I", str(ROOT), str(source), "-o", str(binary),
            ], check=True, timeout=30)
            subprocess.run([str(binary)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
