# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Python selection against the compiled native geometry helper."""

import ast
import itertools
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("g++"), "requires host C++ compiler")
class ReductionCountingParityTests(unittest.TestCase):
    def test_dense_geometry_admission_and_shard_parity(self):
        source = ROOT / "vllm/model_executor/layers/utils.py"
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "wvsplitkrc_dispatch")
        env = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), env)
        dispatch = env[node.name]
        program = r'''
#include "skinny_gemms_contract.h"
#include <iostream>
int main() {
  int64_t n, k, m, cu;
  while (std::cin >> n >> k >> m >> cu) {
    auto g = vllm::skinny_contract::rc_geometry(m, k, n, k, cu, 2147483647);
    std::cout << g.chunkk << ' ' << g.grid << '\n';
  }
}
'''
        cases = list(itertools.product(
            (0, 8, 9, 13, 16, 17, 32, 33, 64, 65, 128, 129),
            (0, 8, 63, 512, 520, 2048, 2816, 2824, 2888, 8192, 12288, 2**31-8),
            (0, 16, 17, 32, 64, 144, 272, 640, 16384),
            (0, 1, 8, 16, 64, 104, 128, 256, 304, 100000, 2**31-1),
        ))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "parity.cc"
            binary = Path(temp) / "parity"
            path.write_text(program)
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-fsanitize=undefined", "-fno-sanitize-recover=all",
                            "-I", str(ROOT / "csrc/rocm"), str(path), "-o", str(binary)],
                           check=True, timeout=30)
            result = subprocess.run([str(binary)], text=True, capture_output=True,
                                    input="".join("%d %d %d %d\n" % c for c in cases),
                                    check=True, timeout=10)
        rows = result.stdout.splitlines()
        self.assertEqual(len(rows), len(cases))
        for case, row in zip(cases, rows):
            cpp_chunk, grid = map(int, row.split())
            chunk, fits = dispatch(*case)
            self.assertEqual(fits, grid > 0, case)
            if fits:
                self.assertEqual(chunk, cpp_chunk, case)


if __name__ == "__main__":
    unittest.main()
