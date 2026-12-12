# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic wheel tests; no network or external dependencies."""

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "wheelhouse", Path(__file__).resolve().parents[2] / "tools/c2o_verify_wheelhouse.py"
)
assert SPEC is not None and SPEC.loader is not None
wheelhouse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wheelhouse)


class WheelhousePolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root / "test_pkg-1.0-py3-none-any.whl"
        self.make_wheel()
        self.item = {
            "filename": self.path.name, "name": "test-pkg", "version": "1.0",
            "sha256": wheelhouse.sha256(self.path), "source": "https://example.com/wheel",
        }
        self.manifest = {"schema_version": 1, "wheels": [self.item]}

    def make_wheel(self, name="test-pkg", extra=None, omit=None):
        with zipfile.ZipFile(self.path, "w") as archive:
            for key, content in {
                "METADATA": f"Metadata-Version: 2.3\nName: {name}\nVersion: 1.0\nRequires-Dist: dependency>=2\n",
                "WHEEL": "Wheel-Version: 1.0\nTag: py3-none-any\n",
                "RECORD": "",
            }.items():
                if key != omit:
                    archive.writestr("test_pkg-1.0.dist-info/" + key, content)
            if extra:
                archive.writestr(extra, "bad")

    def verify(self):
        return wheelhouse.verify(self.root, self.manifest)

    def rehash(self):
        self.item["sha256"] = wheelhouse.sha256(self.path)

    def test_valid_metadata_and_hash(self):
        result = self.verify()
        self.assertEqual(result[0]["requires_dist"], ["dependency>=2"])

    def test_tampered_archive_rejected(self):
        with self.path.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.verify()

    def test_metadata_name_mismatch(self):
        self.make_wheel(name="different")
        self.rehash()
        with self.assertRaisesRegex(ValueError, "METADATA identity"):
            self.verify()

    def test_missing_record(self):
        self.make_wheel(omit="RECORD")
        self.rehash()
        with self.assertRaisesRegex(ValueError, "Missing RECORD"):
            self.verify()

    def test_unsafe_member(self):
        self.make_wheel(extra="../escape")
        self.rehash()
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP member"):
            self.verify()

    def test_extra_file(self):
        (self.root / "extra.whl").touch()
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            self.verify()

    def test_missing_file(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            self.verify()

    def test_duplicate_package(self):
        self.manifest["wheels"].append(dict(self.item))
        with self.assertRaisesRegex(ValueError, "Duplicate wheel"):
            self.verify()

    def test_symlink_rejected(self):
        target = self.root.parent / (self.root.name + "-outside.whl")
        self.path.rename(target)
        self.addCleanup(target.unlink)
        self.path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "Not a regular wheel"):
            self.verify()

    def test_credentials_in_source_rejected(self):
        self.item["source"] = "https://user:password@example.com/wheel"
        with self.assertRaisesRegex(ValueError, "credential-free"):
            self.verify()

    def test_filename_identity_mismatch(self):
        self.item["version"] = "2.0"
        with self.assertRaisesRegex(ValueError, "filename identity mismatch"):
            self.verify()

    def test_empty_manifest_rejected(self):
        self.manifest["wheels"] = []
        with self.assertRaisesRegex(ValueError, "Empty wheel manifest"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
