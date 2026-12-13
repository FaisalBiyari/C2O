# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the approval gate executes before any simulated GPU import."""

import builtins
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


identity = load_module("c2o_native_identity", "c2o_native_identity.py")
preflight = load_module("preflight", "c2o_runtime_preflight.py")


class PreflightIdentityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(preflight, "version_errors", return_value=[]))
        self.enterContext(patch.object(preflight.importlib.metadata, "version",
                                       side_effect=preflight.REFERENCE_PACKAGES.__getitem__))
        self.enterContext(patch.dict(sys.modules, {"c2o_native_identity": identity}))
        self.addCleanup(setattr, sys, "path", list(sys.path))

    def forbid_gpu_imports(self):
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == "torch" or name.startswith("vllm"):
                raise AssertionError("GPU stack must not be imported before approval")
            return original(name, *args, **kwargs)

        self.enterContext(patch.object(builtins, "__import__", guarded))

    def test_missing_approval_fails_before_gpu_import(self):
        self.forbid_gpu_imports()
        report = preflight.run(8)
        self.assertIsNone(report["native_identity"])
        self.assertIn("C2O_NATIVE_MANIFEST", report["errors"][0])
        self.assertEqual(report["devices"], [])

    def test_invalid_digest_fails_before_gpu_import(self):
        self.forbid_gpu_imports()
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "unapproved.json"
            manifest.write_text("{}")
            report = preflight.run(8, manifest, "a" * 64)
        self.assertIn("SHA-256 mismatch", report["errors"][0])
        self.assertIsNone(report["native_identity"])
        self.assertEqual(report["devices"], [])

    def simulate_approved_gpu_stack(self, wrong_origin=False):
        origins = {name: str(ROOT / "vllm" / (name.split(".")[-1] + ".abi3.so"))
                   for name in identity.REQUIRED}
        approval = {"required_origins": origins}
        verifier = self.enterContext(patch.object(identity, "verify_identity", return_value=approval))
        torch = SimpleNamespace(
            version=SimpleNamespace(hip="10.1"),
            __version__=preflight.REFERENCE_PACKAGES["torch"],
            cuda=SimpleNamespace(is_available=lambda: True, get_device_properties=lambda i:
                                 SimpleNamespace(gcnArchName="gfx90a")),
            accelerator=SimpleNamespace(device_count=lambda: 8),
            ops=SimpleNamespace(_rocm_C=SimpleNamespace(wvSplitK=SimpleNamespace(
                default=SimpleNamespace(_schema=preflight.WVSPLITK_SCHEMA)))),
            _C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=lambda *a: True),
        )
        self.enterContext(patch.dict(sys.modules, {"torch": torch}))
        calls = []

        def import_module(name):
            self.assertTrue(verifier.called)
            calls.append(name)
            origin = origins.get(name, str(ROOT / "vllm/__init__.py"))
            if wrong_origin and name == "vllm._rocm_C":
                origin = str(ROOT / "vllm/_rocm_C.old.so")
            return SimpleNamespace(__file__=origin)

        self.enterContext(patch.object(preflight.importlib, "import_module", side_effect=import_module))
        return verifier, calls

    def test_approved_identity_precedes_registration_check(self):
        verifier, calls = self.simulate_approved_gpu_stack()
        report = preflight.run(8, "/approved/native.json", "a" * 64)
        verifier.assert_called_once_with(ROOT, "/approved/native.json", "a" * 64)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["native_schema"], preflight.WVSPLITK_SCHEMA)
        self.assertTrue(set(identity.REQUIRED).issubset(calls))

    def test_wrong_loaded_extension_origin_is_rejected(self):
        self.simulate_approved_gpu_stack(wrong_origin=True)
        report = preflight.run(8, "/approved/native.json", "a" * 64)
        self.assertIn("different approved extension path", report["errors"][0])
        self.assertIsNone(report["native_schema"])


if __name__ == "__main__":
    unittest.main()
