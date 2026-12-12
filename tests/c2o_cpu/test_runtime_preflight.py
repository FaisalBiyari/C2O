# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline checks of the qualification preflight's fail-closed policy."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "preflight", Path(__file__).resolve().parents[2] / "tools/c2o_runtime_preflight.py"
)
assert spec is not None and spec.loader is not None
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def test_exact_reference_versions():
    assert preflight.version_errors((3, 14, 1), preflight.REFERENCE_PACKAGES) == []


@pytest.mark.parametrize("package", list(preflight.REFERENCE_PACKAGES))
@pytest.mark.parametrize("observed", [None, "0.0.0"])
def test_version_mismatch_is_rejected(package, observed):
    versions = dict(preflight.REFERENCE_PACKAGES, **{package: observed})
    assert len(preflight.version_errors((3, 14), versions)) == 1


def test_wrong_python_is_rejected():
    assert preflight.version_errors((3, 12), preflight.REFERENCE_PACKAGES)


def test_checkout_path_is_component_aware(tmp_path):
    root = tmp_path / "C2O"
    assert preflight.is_checkout_module(root / "vllm" / "_rocm_C.abi3.so", root)
    assert not preflight.is_checkout_module(tmp_path / "C2O-old/vllm/__init__.py", root)
    assert not preflight.is_checkout_module(root / "vllm-old/__init__.py", root)
    assert not preflight.is_checkout_module(None, root)


def test_visible_devices_are_exact_and_homogeneous():
    assert preflight.device_errors(["gfx90a:sramecc+:xnack-"] * 8, 8) == []
    assert preflight.device_errors(["gfx90a"] * 7, 8)
    assert preflight.device_errors(["gfx90a"] * 9, 8)
    assert preflight.device_errors(["gfx90a"] * 7 + ["gfx942"], 8)
    assert preflight.device_errors([None], 1)


def test_bad_environment_does_not_import_gpu_stack(monkeypatch):
    def missing(name):
        raise preflight.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(preflight.importlib.metadata, "version", missing)
    report = preflight.run(8)
    assert report["errors"]
    assert report["devices"] == []
    assert report["native_schema"] is None
