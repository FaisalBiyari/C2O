# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device normalization and per-index architecture tests without ROCm."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "c2o_device", Path(__file__).resolve().parents[2] / "vllm/c2o_device.py"
)
assert SPEC is not None and SPEC.loader is not None
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


@pytest.fixture
def devices(monkeypatch):
    current = [1]
    calls = []
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: current[0])

    def properties(index):
        calls.append(index)
        return SimpleNamespace(gcnArchName={0: "gfx942", 1: "gfx90a:sramecc+:xnack-"}[index])

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    policy._is_gfx90a.cache_clear()
    yield current, calls
    policy._is_gfx90a.cache_clear()


def test_cpu_string_on_rocm_is_ineligible(devices):
    assert not policy.c2o_is_gfx90a("cpu")
    assert not policy.c2o_is_gfx90a(torch.device("cpu"))
    assert devices[1] == []


def test_explicit_and_implicit_cuda_devices(devices):
    current, calls = devices
    assert policy.c2o_is_gfx90a("cuda")
    assert policy.c2o_is_gfx90a(torch.device("cuda:1"))
    assert not policy.c2o_is_gfx90a("cuda:0")
    current[0] = 0
    assert not policy.c2o_is_gfx90a("cuda", require_current=True)
    assert not policy.c2o_is_gfx90a("cuda:1", require_current=True)
    assert policy.c2o_is_gfx90a("cuda:1")
    assert calls == [1, 0]


def test_non_rocm_does_not_query_device(devices, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    assert not policy.c2o_is_gfx90a("cuda:1")
    assert devices[1] == []
