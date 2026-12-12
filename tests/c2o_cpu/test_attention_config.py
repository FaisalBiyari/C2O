# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests of C2O attention tuning policy and scratch arithmetic."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "c2o_config", Path(__file__).resolve().parents[2] / "vllm" / "c2o_config.py"
)
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


@pytest.fixture(autouse=True)
def clean_options(monkeypatch):
    for name in (
        "C2O_ATTN_SEGMENTS", "C2O_ATTN_SCRATCH_MAX_MIB", "C2O_PREFILL_BLOCKM",
        "C2O_PREFILL_TILE", "C2O_PREFILL_WARPS", "C2O_PREFILL_STAGES",
        "C2O_ATTN_TILE", "C2O_ATTN_WARPS", "C2O_ATTN_STAGES",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("rows,heads,dim,expected", [
    (3, 4, 256, 256), (128, 32, 256, 16), (32, 16, 256, 128),
    (0, 4, 256, 256), (512, 64, 256, 16),
])
def test_scratch_budget(rows, heads, dim, expected):
    assert config.c2o_scratch_segments(True, rows, heads, dim) == expected
    assert config.c2o_scratch_segments(False, rows, heads, dim) == 16


def test_scratch_budget_override(monkeypatch):
    monkeypatch.setenv("C2O_ATTN_SEGMENTS", "512")
    monkeypatch.setenv("C2O_ATTN_SCRATCH_MAX_MIB", "1")
    assert config.c2o_scratch_segments(True, 8, 4, 128) == 32
    monkeypatch.setenv("C2O_ATTN_SCRATCH_MAX_MIB", "0")
    with pytest.raises(ValueError, match="C2O_ATTN_SCRATCH_MAX_MIB"):
        config.c2o_scratch_segments(True, 8, 4, 128)
    assert config.c2o_scratch_segments(False, 8, 4, 128) == 16


def launch(**overrides):
    args = dict(eligible=True, max_query_len=8, use_3d=False,
                tuned_large_head=False, block_size=32, queries_per_kv=8)
    args.update(overrides)
    return config.c2o_attention_overrides(**args)


def test_phase_isolation(monkeypatch):
    for name, value in {
        "C2O_PREFILL_BLOCKM": "128", "C2O_PREFILL_TILE": "32",
        "C2O_PREFILL_WARPS": "8", "C2O_PREFILL_STAGES": "2",
        "C2O_ATTN_TILE": "16", "C2O_ATTN_WARPS": "4", "C2O_ATTN_STAGES": "1",
    }.items():
        monkeypatch.setenv(name, value)
    assert launch() == (128, 32, 8, 2)
    assert launch(max_query_len=1, use_3d=True) == (None, 16, 4, 1)
    assert launch(max_query_len=1) == (None, None, 4, 1)
    assert launch(max_query_len=3, use_3d=True) == (None,) * 4


@pytest.mark.parametrize("overrides", [
    {"eligible": False}, {"tuned_large_head": True}, {"queries_per_kv": 7},
    {"queries_per_kv": 0}, {"max_query_len": 0},
])
def test_unsupported_launch_keeps_upstream(monkeypatch, overrides):
    monkeypatch.setenv("C2O_PREFILL_BLOCKM", "invalid")
    assert launch(**overrides) == (None,) * 4


@pytest.mark.parametrize("name,value,overrides", [
    ("C2O_PREFILL_BLOCKM", "16", {"queries_per_kv": 32}),
    ("C2O_PREFILL_TILE", "64", {}),
    ("C2O_ATTN_TILE", "32", {"max_query_len": 1, "use_3d": True, "block_size": 16}),
    ("C2O_PREFILL_WARPS", "3", {}),
    ("C2O_PREFILL_STAGES", "0", {}),
])
def test_invalid_launch_rejected(monkeypatch, name, value, overrides):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        launch(**overrides)
