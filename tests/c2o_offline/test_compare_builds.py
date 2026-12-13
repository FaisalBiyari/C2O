# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline byte-identity and provenance-plan policy regression tests."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "compare", Path(__file__).resolve().parents[2] / "tools/c2o_compare_builds.py"
)
assert SPEC is not None and SPEC.loader is not None
builds = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builds)


class CompareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = Path(temp.name) / "a", Path(temp.name) / "b"
        for directory in (self.a, self.b):
            directory.mkdir()
            (directory / "package.whl").write_bytes(b"fixture")
        self.plan = {"schema_version": 1, "source_commit": "a" * 40,
                     "build_input_manifest_sha256": "b" * 64, "runtime_manifest_sha256": "c" * 64,
                     "recipe_sha256": "d" * 64, "artifacts": ["package.whl"]}

    def compare(self):
        return builds.compare(self.a, self.b, self.plan)

    def test_identical(self):
        result = self.compare()
        self.assertTrue(result["byte_identical"])
        self.assertEqual(result["first"], result["second"])

    def test_changed_bytes(self):
        (self.b / "package.whl").write_bytes(b"changed")
        self.assertEqual(self.compare()["differences"], ["package.whl"])

    def test_extra_file(self):
        (self.b / "extra").touch()
        with self.assertRaisesRegex(ValueError, "membership"):
            self.compare()

    def test_invalid_plan(self):
        self.plan["artifacts"] = ["../package.whl"]
        with self.assertRaisesRegex(ValueError, "filenames"):
            self.compare()

    def test_same_directory(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            builds.compare(self.a, self.a, self.plan)

    def test_hardlink_rejected(self):
        (self.b / "package.whl").unlink()
        os.link(self.a / "package.whl", self.b / "package.whl")
        with self.assertRaisesRegex(ValueError, "Shared output inode"):
            self.compare()

    def test_symlink_rejected(self):
        (self.b / "package.whl").unlink()
        (self.b / "package.whl").symlink_to(self.a / "package.whl")
        with self.assertRaises(OSError):
            self.compare()

    def test_missing_input_digest(self):
        self.plan["recipe_sha256"] = "unknown"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
