# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the upstream integration's C2O configuration."""

import importlib.util
from pathlib import Path

import pytest

# Load only the dependency-free module, not vLLM's native extensions.
spec = importlib.util.spec_from_file_location(
    "c2o_config", Path(__file__).resolve().parents[1] / "vllm" / "c2o_config.py"
)
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


def test_segment_default_and_non_cdna2_isolation(monkeypatch):
    monkeypatch.delenv("C2O_ATTN_SEGMENTS", raising=False)
    assert config.c2o_segment_count(True) == 256
    assert config.c2o_segment_count(False) == 16
    monkeypatch.setenv("C2O_ATTN_SEGMENTS", "128")
    assert config.c2o_segment_count(True) == 128
    assert config.c2o_segment_count(False) == 16


@pytest.mark.parametrize("bad", ["0", "-1", "3", "255", "2048", "bad"])
def test_invalid_segments_rejected_only_on_eligible_path(monkeypatch, bad):
    monkeypatch.setenv("C2O_ATTN_SEGMENTS", bad)
    assert config.c2o_segment_count(False) == 16
    with pytest.raises(ValueError, match="C2O_ATTN_SEGMENTS"):
        config.c2o_segment_count(True)


def test_optional_launch_setting(monkeypatch):
    name = "C2O_PREFILL_BLOCKM"
    monkeypatch.delenv(name, raising=False)
    assert config.c2o_int_option(name, choices=(16, 32, 64, 128)) is None
    monkeypatch.setenv(name, "128")
    assert config.c2o_int_option(name, choices=(16, 32, 64, 128)) == 128
    monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match=name):
        config.c2o_int_option(name, choices=(16, 32, 64, 128))


def test_eager_threshold(monkeypatch):
    name = "C2O_EAGER_LCTX_TOKENS"
    monkeypatch.delenv(name, raising=False)
    assert not config.c2o_context_requires_eager(240000)
    monkeypatch.setenv(name, "0")
    assert not config.c2o_context_requires_eager(240000)
    monkeypatch.setenv(name, "65536")
    assert not config.c2o_context_requires_eager(65536)
    assert config.c2o_context_requires_eager(65537)
    monkeypatch.setenv(name, "-1")
    with pytest.raises(ValueError, match=name):
        config.c2o_context_requires_eager(240000)
