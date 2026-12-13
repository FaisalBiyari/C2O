# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sanitizer-backed CPU tests of native quantized GEMM host contracts."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc/rocm"


class QuantContractTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
    def test_bounds_alignment_and_architecture(self):
        program = r'''
#include "skinny_gemms_quant_contract.h"
#include <cassert>
#include <cstdint>
using namespace vllm::skinny_contract;
int main() {
  assert(quant_geometry(4096, 4096, 4, 4096, 4224, 4224, 104, 2147483647, 4));
  assert(quant_geometry(4096, 4096, 8, 2048, 2112, 4096, 32, 65535, 8));
  assert(quant_geometry(1, 16, 1, 16, 16, 16, 1, 1, 4));
  assert(!quant_geometry(4096, 4096, 0, 4096, 4096, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 5, 4096, 4096, 4096, 104, 65535, 4));
  assert(!quant_geometry(0, 4096, 4, 4096, 4096, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 0, 4, 4096, 4096, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4095, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4096, 4095, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4096, 4096, 0, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4096, 4096, 104, 103, 4));
  assert(!quant_geometry(INT64_MAX, 16, 4, 16, 16, 16, 104, 65535, 4));
  assert(!quant_geometry(4096, INT64_MAX, 4, 4096, 4096, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, INT64_MAX, 4096, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4096, INT64_MAX, 104, 65535, 4));
  assert(!quant_geometry(4096, 4096, 4, 4096, 4096, 4096, INT64_MAX, INT64_MAX, 4));
  assert(!quant_geometry(65536, 65536, 4, 65536, 65536, 65536, 104, 65535, 4));
  assert(!quant_extent_fits(3, 4, 0));
  assert(!quant_extent_fits(3, 4, -1));
  assert(aligned_address(4096, 16));
  assert(!aligned_address(4098, 16));
  assert(!aligned_address(0, 16));
  assert(!aligned_address(4096, 0));
  assert(disjoint_bytes(4096, 16, 4112, 16));
  assert(disjoint_bytes(4112, 16, 4096, 16));
  assert(!disjoint_bytes(4096, 17, 4112, 16));
  assert(!disjoint_bytes(4096, 16, 4096, 16));
  assert(!disjoint_bytes(UINTPTR_MAX - 7, 16, 4096, 16));
  assert(!disjoint_bytes(4096, 16, UINTPTR_MAX - 7, 16));
  assert(!disjoint_bytes(4096, 0, 4112, 16));
  assert(fp8_arch("gfx942:sramecc+:xnack-"));
  assert(fp8_arch("gfx950"));
  assert(fp8_arch("gfx1170"));
  assert(fp8_arch("gfx1171"));
  assert(fp8_arch("gfx1200"));
  assert(fp8_arch("gfx1201"));
  assert(!fp8_arch("gfx90a"));
  assert(!fp8_arch("gfx1250"));
  assert(!fp8_arch("gfx9420"));
  for (const auto arch : {"gfx1100", "gfx1101", "gfx1102", "gfx1103",
                          "gfx1150", "gfx1151", "gfx1152", "gfx1153",
                          "gfx1170", "gfx1171", "gfx1200", "gfx1201"}) {
    assert(rdna_arch(arch));
  }
  assert(rdna_arch("gfx1151:xnack-"));
  assert(!rdna_arch("gfx1250"));
  assert(!rdna_arch("gfx90a"));
  assert(!rdna_arch("gfx11510"));
  assert(swmmac_arch("gfx1201:xnack-"));
  assert(!swmmac_arch("gfx12010"));
  assert(!swmmac_arch("gfx950"));
}
'''
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "contract.cc"
            binary = Path(directory) / "contract"
            source.write_text(program)
            subprocess.run([
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-I", str(ROOT), str(source), "-o", str(binary),
            ], check=True, timeout=30)
            subprocess.run([str(binary)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
