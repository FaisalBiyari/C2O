# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic ELF fixtures and real Git checkouts; never import native code."""

import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "identity", Path(__file__).resolve().parents[2] / "tools/c2o_native_identity.py"
)
assert SPEC is not None and SPEC.loader is not None
identity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(identity)


class NativeIdentityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.root.mkdir()
        self.pkg = self.root / "vllm"
        self.pkg.mkdir()
        self.source = self.pkg / "__init__.py"
        self.source.write_text("# fixture\n")
        self.git("init", "-q")
        self.git("add", "vllm/__init__.py")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "commit", "-qm", "fixture")
        for name in identity.REQUIRED:
            (self.pkg / (name.split(".")[-1] + ".abi3.so")).write_bytes(b"\x7fELFfixture")
        self.artifact = self.pkg / "_rocm_C.abi3.so"
        self.manifest_path = Path(temp.name) / "approved.json"
        self.manifest = identity.draft_manifest(self.root, "a" * 64)
        self.approve()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.root), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def approve(self):
        self.manifest_path.write_text(json.dumps(self.manifest, sort_keys=True))
        self.digest = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()

    def verify(self):
        return identity.verify_identity(self.root, self.manifest_path, self.digest)

    def test_approved_inventory(self):
        report = self.verify()
        self.assertEqual(set(report["required_origins"]), set(identity.REQUIRED))
        self.assertEqual(report["artifacts"], self.manifest["artifacts"])
        self.assertEqual(report["manifest_sha256"], self.digest)

    def test_missing_approval(self):
        with self.assertRaisesRegex(ValueError, "required"):
            identity.verify_identity(self.root, self.manifest_path, None)

    def test_wrong_approval_digest(self):
        self.digest = "b" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.verify()

    def test_changed_binary_same_size(self):
        self.artifact.write_bytes(b"\x7fELFstale!!")
        with self.assertRaisesRegex(ValueError, "artifact size/SHA-256 mismatch"):
            self.verify()

    def test_missing_binary(self):
        self.artifact.unlink()
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            self.verify()

    def test_unapproved_extra_shared_library(self):
        (self.pkg / "extra.so.1").write_bytes(b"\x7fELFextra")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.verify()

    def test_unapproved_elf_without_suffix(self):
        (self.pkg / "vllm-rs").write_bytes(b"\x7fELFextra")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.verify()

    def test_wrong_source_commit(self):
        self.manifest["source_commit"] = "b" * 40
        self.approve()
        with self.assertRaisesRegex(ValueError, "Git commit/tree"):
            self.verify()

    def test_wrong_source_tree(self):
        self.manifest["source_tree"] = "b" * 40
        self.approve()
        with self.assertRaisesRegex(ValueError, "Git commit/tree"):
            self.verify()

    def test_dirty_tracked_source(self):
        self.source.write_text("# changed\n")
        with self.assertRaisesRegex(ValueError, "dirty"):
            self.verify()

    def test_assume_unchanged_rejected(self):
        self.git("update-index", "--assume-unchanged", "vllm/__init__.py")
        with self.assertRaisesRegex(ValueError, "assume-unchanged"):
            self.verify()

    def test_skip_worktree_rejected(self):
        self.git("update-index", "--skip-worktree", "vllm/__init__.py")
        with self.assertRaisesRegex(ValueError, "skip-worktree"):
            self.verify()

    def test_git_selector_environment_ignored(self):
        with patch.dict(os.environ, {"GIT_DIR": "/nonexistent", "GIT_WORK_TREE": "/"}):
            self.verify()

    def test_reject_symlink_artifact(self):
        original = self.artifact.with_suffix(".old")
        self.artifact.rename(original)
        self.artifact.symlink_to(original)
        with self.assertRaises((OSError, ValueError)):
            self.verify()

    def test_reject_symlink_directory(self):
        (self.pkg / "overlay").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.verify()

    def test_reject_symlink_manifest(self):
        original = self.manifest_path.with_suffix(".old")
        self.manifest_path.rename(original)
        self.manifest_path.symlink_to(original)
        with self.assertRaises(OSError):
            self.verify()

    def test_manifest_path_escape(self):
        self.manifest["artifacts"]["vllm/../evil.so"] = next(iter(self.manifest["artifacts"].values()))
        self.approve()
        with self.assertRaisesRegex(ValueError, "artifact path"):
            self.verify()

    def test_duplicate_json_key(self):
        raw = self.manifest_path.read_bytes().replace(b'{"artifacts":', b'{"schema_version": 1, "artifacts":', 1)
        self.manifest_path.write_bytes(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "Duplicate manifest key"):
            self.verify()

    def test_required_extension_cannot_be_python_stub(self):
        self.artifact.unlink()
        (self.pkg / "_rocm_C.py").write_text("raise AssertionError('must not import')\n")
        with self.assertRaisesRegex(ValueError, "Required native extension"):
            identity.draft_manifest(self.root, "a" * 64)

    def test_nonregular_native_file_rejected_without_blocking(self):
        os.mkfifo(self.pkg / "pipe.so")
        with self.assertRaisesRegex(ValueError, "Not a regular file"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
