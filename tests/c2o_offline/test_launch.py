# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launcher policy regression; no vLLM, accelerator or third-party imports."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "launch", Path(__file__).resolve().parents[2] / "tools/c2o_launch.py"
)
assert SPEC is not None and SPEC.loader is not None
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


class LaunchPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = {"MODEL": self.tmp.name}

    def test_baseline_disables_experimental_flags(self):
        args, env = launch.launch_config("mtp2", dict(
            self.env, C2O_PAD_GEMM="1", C2O_PREFILL_TILE="32",
            NCCL_PROTO="LL", PYTORCH_TUNABLEOP_ENABLED="1",
            PYTORCH_TUNABLEOP_FILENAME="old.csv", PYTHONPATH="untrusted",
        ))
        self.assertEqual(env["C2O_ATTN_SEGMENTS"], "16")
        self.assertEqual(env["C2O_PAD_GEMM"], "0")
        self.assertEqual(env["PYTORCH_TUNABLEOP_ENABLED"], "0")
        for name in ("C2O_PREFILL_TILE", "NCCL_PROTO", "PYTORCHPATH",
                     "PYTORCH_TUNABLEOP_FILENAME", "PYTHONPATH"):
            self.assertNotIn(name, env)
        self.assertIn("--speculative-config", args)
        self.assertNotIn("--trust-remote-code", args)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")

    def test_profiles_preserve_historical_geometry_and_opt_in_transport(self):
        for profile, rows, proto in (("mtp2", "1", "LL"), ("nomtp-c3", "3", "Simple")):
            with self.subTest(profile=profile):
                args, env = launch.launch_config(profile, dict(
                    self.env, C2O_EXPERIMENTAL_TUNING="1", CUDA_VISIBLE_DEVICES="7,6",
                ))
                self.assertEqual(args[args.index("--max-num-seqs") + 1], rows)
                self.assertEqual(env["NCCL_PROTO"], proto)
                self.assertEqual(env["C2O_ATTN_SEGMENTS"], "256")
                self.assertEqual(env["C2O_PAD_GEMM"], "1")
                self.assertEqual(env["C2O_FORCE_MM"], "0")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7,6")
                self.assertEqual("--speculative-config" in args, profile == "mtp2")

    def test_nonloopback_rejected_even_with_key(self):
        for host in ("0.0.0.0", "::", "192.0.2.1", "localhost"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                launch.launch_config("mtp2", dict(self.env, HOST=host, VLLM_API_KEY="secret"))

    def test_invalid_ports(self):
        for port in ("0", "65536", "abc", "-1"):
            with self.subTest(port=port), self.assertRaises(ValueError):
                launch.launch_config("mtp2", dict(self.env, PORT=port))

    def test_remote_or_missing_model_rejected(self):
        for model in ("", "some-org/some-model", self.tmp.name + "/missing"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                launch.launch_config("mtp2", {"MODEL": model})

    def test_local_code_requires_opt_in_and_secret_not_in_argv(self):
        args, env = launch.launch_config("mtp2", dict(
            self.env, C2O_TRUST_LOCAL_MODEL_CODE="1", VLLM_API_KEY="secret",
            HOST="::1",
        ))
        self.assertIn("--trust-remote-code", args)
        self.assertNotIn("secret", args)
        self.assertEqual(env["VLLM_API_KEY"], "secret")

    def test_force_mm_without_new_cache_qualification_rejected(self):
        with self.assertRaisesRegex(ValueError, "requalification"):
            launch.launch_config("mtp2", dict(
                self.env, C2O_EXPERIMENTAL_TUNING="1", C2O_FORCE_MM="1",
            ))

    def test_invalid_boolean_rejected(self):
        for name in ("C2O_EXPERIMENTAL_TUNING", "C2O_TRUST_LOCAL_MODEL_CODE"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                launch.launch_config("mtp2", dict(self.env, **{name: "yes"}))


if __name__ == "__main__":
    unittest.main()
