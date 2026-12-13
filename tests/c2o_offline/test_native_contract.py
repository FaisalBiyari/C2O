# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only geometry tests; no HIP headers or accelerator required."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc" / "rocm"


@unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
class NativeContractTests(unittest.TestCase):
    def test_compiled_geometry_and_alignment(self):
        program = r'''
#include "skinny_gemms_contract.h"
#include <cassert>
#include <cstdint>
using namespace vllm::skinny_contract;
int main() {
  // MI250 and RDNA padded-weight shapes; preserve smaller positive grids.
  assert(wv_geometry(124160, 5120, 4, 5120, 5120, 104, 2147483647));
  assert(wv_geometry(16, 1024, 3, 1088, 1024, 1, 1000));
  assert(wv_geometry(1, 8, 1, 8, 8, 104, 1000));
  for (auto n : {0, 6}) assert(!wv_geometry(16, 64, n, 64, 64, 104, 1000));
  for (auto k : {0, -8, 63}) assert(!wv_geometry(16, k, 3, 64, k, 104, 1000));
  for (auto cu : {0, -1, 1001}) assert(!wv_geometry(16, 64, 3, 64, 64, cu, 1000));
  assert(!wv_geometry(16, 64, 3, 56, 64, 104, 1000));
  assert(!wv_geometry(16, 64, 3, 65, 64, 104, 1000));
  assert(!wv_geometry(16, 64, 3, 64, 128, 104, 1000));
  assert(!wv_geometry(INT64_MAX, 64, 3, 64, 64, 104, 1000));
  assert(!wv_geometry(65536, 65536, 3, 65536, 65536, 104, 1000));
  assert(!wv_geometry(16, 64, 3, INT64_MAX, 64, 104, 1000));
  assert(!wv_geometry(16, 64, 3, 64, 64, INT64_MAX, INT64_MAX));
  assert(vector_width_ok(64, 64, 64, 4096, 8192, 8));
  assert(vector_width_ok(64, 64, 64, 4096, 8192, 16));
  assert(!vector_width_ok(64, 64, 64, 4112, 8192, 16));
  assert(!vector_width_ok(64, 72, 64, 4096, 8192, 16));
  assert(!vector_width_ok(64, 64, 64, 4098, 8192, 8));
  assert(!vector_width_ok(64, 64, 64, 0, 8192, 8));
  assert(!vector_width_ok(64, 64, 64, 4096, 8192, 0));
  // 16 wave limit: gfx90a can reduce K=8192; wave32 cannot.
  assert(llmm1_threads(16, 8192, 1, 4, 64, 1024, 1000) == 1024);
  assert(llmm1_threads(16, 4096, 1, 4, 32, 1024, 1000) == 512);
  assert(llmm1_threads(16, 8192, 1, 4, 32, 1024, 1000) == 0);
  assert(llmm1_threads(16, 8, 1, 2, 64, 1024, 1000) == 64);
  assert(llmm1_threads(16, 8, 1, 16, 32, 1024, 1000) == 256);
  assert(llmm1_threads(16, 8192, 1, 4, 64, 512, 1000) == 0);
  assert(llmm1_threads(16, 8200, 1, 4, 64, 1024, 1000) == 0);
  assert(llmm1_threads(18, 64, 1, 4, 64, 1024, 1000) == 0);
  assert(llmm1_threads(16, 64, 1, 0, 64, 1024, 1000) == 0);
  assert(llmm1_threads(16, 64, 1, 3, 64, 1024, 1000) == 0);
  assert(llmm1_threads(16, 64, 2, 4, 64, 1024, 1000) == 0);
  assert(llmm1_threads(16, 63, 1, 4, 64, 1024, 1000) == 0);
  assert(llmm1_threads(INT64_MAX, 64, 1, 4, 64, 1024, 1000) == 0);
  assert(llmm1_threads(16, 64, 1, 4, 64, 1024, 3) == 0);
}
'''
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "contract.cc"
            binary = Path(temp) / "contract"
            source.write_text(program)
            subprocess.run(
                ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=undefined", "-fno-sanitize-recover=all",
                 "-I", str(ROOT), str(source), "-o", str(binary)],
                check=True, timeout=30,
            )
            subprocess.run([str(binary)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
