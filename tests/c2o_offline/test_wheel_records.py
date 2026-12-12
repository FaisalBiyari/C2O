# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic wheels exercise the stricter RECORD gate."""

import base64
import csv
import hashlib
import importlib.util
import io
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "records", Path(__file__).resolve().parents[2] / "tools/c2o_verify_records.py"
)
assert SPEC is not None and SPEC.loader is not None
records = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(records)


class RecordTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "example-1.0-py3-none-any.whl"
        self.record = "example-1.0.dist-info/RECORD"
        self.payload = {"example.py": b"x = 1\n", "example-1.0.dist-info/METADATA": b"Name: example\nVersion: 1.0\n", "example-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\n"}

    def make(self, *, mutate=None, extra=None, alg="sha256", symlink=False):
        rows = []
        for name, content in self.payload.items():
            digest = base64.urlsafe_b64encode(hashlib.new(alg, content).digest()).decode().rstrip("=")
            rows.append([name, alg + "=" + digest, str(len(content))])
        rows.append([self.record, "", ""])
        if mutate:
            mutate(rows)
        out = io.StringIO(newline="")
        csv.writer(out).writerows(rows)
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, content in self.payload.items():
                archive.writestr(name, content)
            archive.writestr(self.record, out.getvalue())
            if extra is not None:
                archive.writestr(extra, b"extra")
            if symlink:
                info = zipfile.ZipInfo("link")
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(info, "example.py")
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def reject(self, message, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            records.audit_archive(self.path, self.make(**kwargs))

    def test_valid_sha256_and_sha512(self):
        for alg in ("sha256", "sha512"):
            self.assertEqual(records.audit_archive(self.path, self.make(alg=alg))["members"], 4)

    def test_outer_hash_mismatch(self):
        self.make()
        with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
            records.audit_archive(self.path, "0" * 64)

    def test_inner_hash_mismatch(self):
        self.reject("RECORD hash mismatch", mutate=lambda r: r[0].__setitem__(1, "sha256=AAAA"))

    def test_size_mismatch(self):
        self.reject("RECORD size mismatch", mutate=lambda r: r[0].__setitem__(2, "0"))

    def test_unlisted_member(self):
        self.reject("RECORD missing members", extra="unlisted.py")

    def test_missing_self_row(self):
        self.reject("RECORD missing members", mutate=lambda r: r.pop())

    def test_duplicate_row(self):
        self.reject("duplicate RECORD", mutate=lambda r: r.append(r[0]))

    def test_weak_digest(self):
        self.reject("Unsupported/missing", alg="sha1")

    def test_empty_digest(self):
        self.reject("Unsupported/missing", mutate=lambda r: r[0].__setitem__(1, ""))

    def test_self_hash_rejected(self):
        self.reject("must not hash itself", mutate=lambda r: r[-1].__setitem__(1, "sha256=AAAA"))

    def test_unsafe_paths(self):
        for name in ("../escape", "a//b", "a/./b", "C:/escape", "/abs", "a\\b"):
            with self.subTest(name=name):
                self.reject("Unsafe wheel path", extra=name)

    def test_symlink_rejected(self):
        self.reject("special/encrypted", symlink=True)

    def test_file_directory_collision(self):
        self.reject("File/directory collision", extra="example.py/child")

    def test_legacy_signature_not_supported(self):
        self.reject("Legacy RECORD signature", extra=self.record + ".jws")

    def test_symlink_archive_rejected(self):
        digest = self.make()
        target = self.path.with_suffix(".target")
        self.path.rename(target)
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            records.audit_archive(self.path, digest)


if __name__ == "__main__":
    unittest.main()
