# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic verified-inventory fixtures; no installed package imports."""

import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "sbom", Path(__file__).resolve().parents[2] / "tools/c2o_make_sbom.py"
)
assert SPEC is not None and SPEC.loader is not None
sbom = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sbom)


class SbomTests(unittest.TestCase):
    def setUp(self):
        self.wheels = [
            {"name": "Torch_Test", "version": "2.0+rocm10.1", "sha256": "a" * 64,
             "filename": "torch_test-2.0+rocm10.1-py3-none-any.whl", "record": {"members": 4}},
            {"name": "dep", "version": "1.0", "sha256": "b" * 64,
             "filename": "dep-1.0-py3-none-any.whl", "record": {"members": 5}},
        ]
        self.closure = {"packages": {"torch-test": {"version": "2.0+rocm10.1", "extras": ["gpu"]},
                                     "dep": {"version": "1.0", "extras": []}},
                        "edges": [("<root>", "torch-test", "torch-test[gpu]"), ("torch-test", "dep", "dep")]}

    def build(self, **kwargs):
        options = {"commit": "c" * 40, "manifest_hash": "d" * 64, "roots_hash": "e" * 64,
                   "target": {"python_version": "3.14"}}
        options.update(kwargs)
        return sbom.build_bom(self.wheels, self.closure, **options)

    def test_graph_and_hashes(self):
        result = self.build()
        ref = "pkg:pypi/torch-test@2.0%2Brocm10.1"
        graph = {d["ref"]: d["dependsOn"] for d in result["dependencies"]}
        self.assertEqual(graph, {sbom.ROOT_REF: [ref], ref: ["pkg:pypi/dep@1.0"], "pkg:pypi/dep@1.0": []})
        self.assertEqual(result["components"][1]["hashes"][0]["content"], "a" * 64)
        self.assertEqual(result["compositions"][0]["aggregate"], "incomplete")
        self.assertNotIn("vulnerabilities", result)

    def test_deterministic(self):
        first = self.build()
        self.wheels.reverse()
        self.closure["edges"].reverse()
        self.assertEqual(first, self.build())

    def test_wrong_version(self):
        self.wheels[0]["version"] = "2.1"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.build()

    def test_missing_wheel(self):
        self.wheels.pop()
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            self.build()

    def test_invalid_hash(self):
        self.wheels[0]["sha256"] = "unknown"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.build()

    def test_unreachable_package(self):
        self.closure["edges"].pop()
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            self.build()

    def test_bad_commit(self):
        with self.assertRaisesRegex(ValueError, "Git commit"):
            self.build(commit="main")

    def test_missing_record(self):
        self.wheels[0]["record"]["members"] = 0
        with self.assertRaisesRegex(ValueError, "RECORD evidence"):
            self.build()


if __name__ == "__main__":
    unittest.main()
