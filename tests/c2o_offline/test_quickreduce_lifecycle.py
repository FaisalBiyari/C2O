# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the actual native host lifecycle with fault-injected HIP doubles."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "csrc/rocm/quickreduce"


@unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
class QuickReduceLifecycleTests(unittest.TestCase):
    def test_partial_initialization_and_device_owned_cleanup(self):
        source = (ROOT / "quick_reduce.h").read_text()
        begin = source.index("struct DeviceComms {")
        end = source.index("  template <typename T, bool cast_bf2half>", begin)
        host = r'''
#include "quick_reduce_contract.h"
#include <cassert>
#include <cstdio>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>
using namespace quickreduce;
constexpr int kTileSize = 32768, kMaxNumBlocks = 1216;
using hipError_t = int;
constexpr int hipSuccess = 0, hipDeviceMallocUncached = 1;
constexpr int hipMemcpyHostToDevice = 1, hipIpcMemLazyEnablePeerAccess = 1;
struct hipIpcMemHandle_t { void* ptr; };
int current = 0, fail_at = 0, step = 0, syncs = 0;
std::map<void*, int> allocations, mappings;
bool fail() { return ++step == fail_at; }
int hipGetDevice(int* p) { *p = current; return 0; }
int hipSetDevice(int d) { current = d; return 0; }
int hipDeviceSynchronize() { ++syncs; return 0; }
int allocate(void** p, size_t bytes) {
  assert(bytes > 0);
  if (fail()) return 1;
  // The pointer table is deliberately never copied to host-accessible data.
  *p = new char[1];
  allocations.emplace(*p, current);
  return 0;
}
int hipExtMallocWithFlags(void** p, size_t n, int) { return allocate(p, n); }
template<class T> int hipMalloc(T** p, size_t n) {
  return allocate(reinterpret_cast<void**>(p), n);
}
int hipMemset(void* p, int, size_t) {
  assert(allocations.at(p) == current);
  return fail();
}
int hipMemcpy(void* p, const void*, size_t, int) {
  assert(allocations.at(p) == current);
  return fail();
}
int hipIpcGetMemHandle(hipIpcMemHandle_t* h, void* p) {
  if (fail()) return 1;
  h->ptr = p;
  return 0;
}
int hipIpcOpenMemHandle(void** p, hipIpcMemHandle_t, int) {
  if (fail()) return 1;
  *p = new char[1];
  mappings.emplace(*p, current);
  return 0;
}
int hipIpcCloseMemHandle(void* p) {
  assert(mappings.at(p) == current);
  mappings.erase(p);
  delete[] static_cast<char*>(p);
  return 0;
}
int hipFree(void* p) {
  assert(allocations.at(p) == current);
  allocations.erase(p);
  delete[] static_cast<char*>(p);
  return 0;
}
#define HIP_CHECK(expr) do { if ((expr) != hipSuccess) throw std::runtime_error("mock HIP failure"); } while (0)
'''
        checks = r'''
};
int main() {
  {
    DeviceComms small, large;
    current = 0;
    small.init(2, 0, 16);
    current = 1;
    large.init(4, 1, kDefaultMaxMessageBytes);
    assert(small.phase_bytes == 32768 && large.phase_bytes == 1216 * 32768);
    large.open_ipc_handles(std::vector<hipIpcMemHandle_t>(4));
    assert(mappings.size() == 3 && large.handles_open);
    try { large.open_ipc_handles(std::vector<hipIpcMemHandle_t>(4)); assert(false); }
    catch (const std::invalid_argument&) {}
    current = 0;
    large.destroy();
    assert(current == 0 && syncs == 1 && mappings.empty());
    large.destroy();
    small.destroy();
    assert(allocations.empty());
    small.init(2, 0);
    assert(small.kMaxProblemSize == kDefaultMaxMessageBytes);
  }
  assert(allocations.empty() && mappings.empty());
  for (int fault = 1; fault <= 6; ++fault) {
    step = 0;
    fail_at = fault;
    try { DeviceComms c; c.init(4, 0, 16); assert(false); }
    catch (const std::runtime_error&) {}
    assert(allocations.empty() && mappings.empty());
  }
  // Fail the second IPC mapping or the pointer-table upload after init.
  for (int fault : {2, 4}) {
    fail_at = 0;
    step = 0;
    {
      DeviceComms c;
      c.init(4, 0, 16);
      step = 0;
      fail_at = fault;
      try { c.open_ipc_handles(std::vector<hipIpcMemHandle_t>(4)); assert(false); }
      catch (const std::runtime_error&) {}
      assert(!c.handles_open && !mappings.empty());
    }
    assert(allocations.empty() && mappings.empty());
  }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            code = Path(tmp) / "lifecycle.cc"
            binary = Path(tmp) / "lifecycle"
            code.write_text(host + source[begin:end] + checks)
            subprocess.run([
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=undefined", "-fno-sanitize-recover=all",
                "-I", str(ROOT), str(code), "-o", str(binary),
            ], check=True, timeout=30)
            subprocess.run([str(binary)], check=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
