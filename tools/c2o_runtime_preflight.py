#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only preflight for the pinned C2O ROCm qualification environment."""

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

REFERENCE_PYTHON = (3, 14)
REFERENCE_PACKAGES = {
    "rocm": "10.1.0",
    "torch": "2.14.0+rocm10.1.0",
    "torchvision": "0.29.2+rocm10.1.0",
    "triton": "3.8.0+git669b31ac.rocm10.1.0",
}
REFERENCE_UPSTREAM = "cd6fd0b56734ff613cbba68317ad663b8c0e6b64"
WVSPLITK_SCHEMA = (
    "_rocm_C::wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, "
    "int CuCount) -> Tensor"
)


def version_errors(python_version, versions):
    errors = []
    if tuple(python_version[:2]) != REFERENCE_PYTHON:
        errors.append("Qualification reference requires Python 3.14")
    for name, expected in REFERENCE_PACKAGES.items():
        observed = versions.get(name)
        if observed != expected:
            errors.append(f"{name}: expected {expected}, found {observed or 'missing'}")
    return errors


def is_checkout_module(origin, root):
    return bool(origin) and Path(origin).resolve().is_relative_to(
        Path(root).resolve() / "vllm"
    )


def device_errors(architectures, required):
    errors = []
    if len(architectures) != required:
        errors.append(f"Expected exactly {required} visible devices, found {len(architectures)}")
    for index, arch in enumerate(architectures):
        if not isinstance(arch, str) or arch.split(":", 1)[0] != "gfx90a":
            errors.append(f"Visible device {index} is not gfx90a: {arch!r}")
    return errors


def run(required_devices, manifest_path=None, approved_sha256=None):
    root = Path(__file__).resolve().parents[1]
    versions = {}
    for name in REFERENCE_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report = {
        "reference_upstream": REFERENCE_UPSTREAM,
        "python": sys.version.split()[0],
        "packages": versions,
        "checkout": str(root),
        "devices": [],
        "native_identity": None,
        "native_schema": None,
        "errors": version_errors(sys.version_info, versions),
        "scope": "approved native bytes, metadata, device and operator registration; no kernel launch or provenance attestation",
    }
    # Fail closed before importing or initializing an incompatible stack.
    if report["errors"]:
        return report
    try:
        from c2o_native_identity import verify_identity

        report["native_identity"] = verify_identity(root, manifest_path, approved_sha256)
        import torch

        if torch.version.hip is None or not torch.cuda.is_available():
            raise RuntimeError("PyTorch has no available HIP devices")
        if torch.__version__ != REFERENCE_PACKAGES["torch"]:
            raise RuntimeError(f"Imported torch differs from metadata: {torch.__version__}")
        architectures = [
            getattr(torch.cuda.get_device_properties(i), "gcnArchName", None)
            for i in range(torch.accelerator.device_count())
        ]
        report["devices"] = architectures
        report["errors"].extend(device_errors(architectures, required_devices))
        if report["errors"]:
            return report
        # Put the candidate checkout first, not a similarly named sibling or
        # site-packages overlay. Verify every relevant imported module's path.
        sys.path.insert(0, str(root))
        origins = report["native_identity"]["required_origins"]
        for name in (
            "vllm", *origins, "vllm.model_executor.c2o_smm",
        ):
            module = importlib.import_module(name)
            origin = getattr(module, "__file__", None)
            if not is_checkout_module(origin, root):
                raise RuntimeError(f"{name} loaded outside candidate checkout")
            if name in origins and Path(origin).resolve() != Path(origins[name]):
                raise RuntimeError(f"{name} loaded from a different approved extension path")
        schema = str(torch.ops._rocm_C.wvSplitK.default._schema)
        report["native_schema"] = schema
        if schema != WVSPLITK_SCHEMA:
            raise RuntimeError(f"Unexpected wvSplitK schema: {schema}")
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "_rocm_C::wvSplitK", "CUDA"
        ):
            raise RuntimeError("wvSplitK CUDA/HIP dispatch kernel is not registered")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, default=8, help="exact visible gfx90a count")
    parser.add_argument("--native-manifest", default=os.environ.get("C2O_NATIVE_MANIFEST"))
    parser.add_argument("--native-manifest-sha256", default=os.environ.get("C2O_NATIVE_MANIFEST_SHA256"))
    args = parser.parse_args()
    if args.devices <= 0:
        parser.error("--devices must be positive")
    report = run(args.devices, args.native_manifest, args.native_manifest_sha256)
    report["passed"] = not report["errors"]
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
