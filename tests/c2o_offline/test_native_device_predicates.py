# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile only the host predicates with simulated current-device properties."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc" / "rocm"


class NativeDevicePredicates(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
    def test_device_switch_does_not_reuse_first_architecture(self):
        source = (ROOT / "skinny_gemms.cuh").read_text()
        start = source.index("inline int get_lds_size() {")
        end = source.index("template <typename T>\nstruct scalar", start)
        host = r'''
#include <cassert>
#include <string_view>
struct Props { const char* gcnArchName; };
Props props[] = {{"gfx90a:sramecc+:xnack-"}, {"gfx950"}, {"gfx1201"},
                 {"gfx1170"}, {"gfx1151"}, {"gfx1152"}, {"gfx942"}};
int current = 0;
Props* get_device_prop() { return &props[current]; }
'''
        checks = r'''
int main() {
  assert(get_lds_size() == 64 * 1024 && !on_gfx1x() && !on_gfx950());
  current = 1;
  assert(get_lds_size() == 160 * 1024 && on_gfx950() && !on_gfx1x());
  current = 2;
  assert(get_lds_size() == 64 * 1024 && on_gfx1x() && on_gfx12() && on_gfx120x());
  current = 3;
  assert(on_gfx117x() && on_gfx1x() && !on_gfx12() && !on_gfx120x());
  current = 4;
  assert(on_gfx1151() && !on_gfx1150_class());
  current = 5;
  assert(!on_gfx1151() && on_gfx1150_class());
  current = 6;
  assert(!on_gfx950() && !on_gfx1x() && get_lds_size() == 64 * 1024);
  current = 0;
  assert(!on_gfx117x() && !on_gfx1150_class() && !on_gfx120x());
  assert(get_lds_size() == 64 * 1024);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predicates.cc"
            binary = Path(tmp) / "predicates"
            path.write_text(host + source[start:end] + checks)
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Werror", str(path), "-o", str(binary)], check=True, timeout=30)
            subprocess.run([str(binary)], check=True, timeout=5)

    def test_swmmac_architecture_check_after_device_guard(self):
        source = (ROOT / "skinny_gemms_swmmac.cu").read_text()
        self.assertEqual(source.count("DeviceGuard device_guard("), 1)
        self.assertLess(source.index("in_a.device() == in_b.device()"), source.index("DeviceGuard device_guard("))
        self.assertLess(source.index("DeviceGuard device_guard("), source.index("STD_TORCH_CHECK(on_gfx120x()"))


if __name__ == "__main__":
    unittest.main()
