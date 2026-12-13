# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute the query-row and QQ-bias helpers on CPU, not Triton codegen."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "vllm/v1/attention/ops/triton_attention_helpers.py"
SPEC = importlib.util.spec_from_file_location(
    "layout", ROOT / "vllm/c2o_attention_layout.py"
)
assert SPEC is not None and SPEC.loader is not None
layout = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(layout)


@pytest.fixture
def helpers():
    data = torch.arange(15, dtype=torch.float32)
    reads = []

    def load(offsets, *, mask, other):
        indices = offsets[mask]
        reads.extend(indices.tolist())
        assert ((indices >= 0) & (indices < data.numel())).all()
        result = torch.full(offsets.shape, other, dtype=data.dtype)
        result[mask] = data[indices]
        return result

    names = {"map_query_rows", "load_qq_bias_tile"}
    nodes = [n for n in ast.parse(SOURCE.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    for node in nodes:
        node.decorator_list = []
    env = {"tl": SimpleNamespace(constexpr=None, load=load)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), env)
    return SimpleNamespace(**{n: env[n] for n in names}, reads=reads)


@pytest.mark.parametrize("group,block_m", [
    (group, block_m) for group in (1, 2, 3, 5, 7, 8, 12, 16, 17, 24, 32)
    for block_m in (16, 32, 64, 128) if group <= block_m
])
def test_exact_once_only_query_rows(helpers, group, block_m):
    block_q = block_m // group
    for length in (1, 2, 3, 7, 17, 31):
        counts = torch.zeros((length, group), dtype=torch.int32)
        lane = torch.arange(block_m)
        for block in range((length + block_q - 1) // block_q):
            pos, valid = helpers.map_query_rows(lane, block, length, block_q, group)
            counts[pos[valid], lane[valid] % group] += 1
            assert ((pos[valid] // block_q) == block).all()
        assert counts.eq(1).all()


def test_old_seven_head_mapping_duplicates_next_block(helpers):
    lane = torch.arange(16)
    old_pos = lane // 7
    assert old_pos[-2:].tolist() == [2, 2]
    pos, valid = helpers.map_query_rows(lane, 0, 5, 2, 7)
    assert pos[-2:].tolist() == [2, 2]
    assert not valid[-2:].any()


def test_qq_bias_masks_invalid_rows_and_padded_columns(helpers):
    # Three logical columns in a five-element padded row. The final query
    # row is invalid, and the backing storage ends before that row.
    rows = torch.tensor([0, 5, 10, 15])[:, None]
    keys = torch.arange(4, 11)
    valid = torch.tensor([True, True, True, False])
    result = helpers.load_qq_bias_tile(rows, keys, 5, 3, valid)
    assert helpers.reads == [0, 1, 2, 5, 6, 7, 10, 11, 12]
    assert result[-1].eq(0).all()
    assert result[:, 0].eq(0).all()
    assert result[:, 4:].eq(0).all()


@pytest.mark.parametrize("heads", [(28, 4, 4, 28), (12, 4, 4, 12), (32, 32, 32, 32)])
def test_valid_gqa_heads(heads):
    assert layout.gqa_group_size(*heads) == heads[0] // heads[1]


@pytest.mark.parametrize("heads", [(0, 1, 1, 0), (7, 0, 0, 7), (7, 3, 3, 7),
                                  (12, 4, 3, 12), (12, 4, 4, 11), (2, 4, 4, 2)])
def test_invalid_gqa_heads(heads):
    with pytest.raises(ValueError, match="evenly grouped"):
        layout.gqa_group_size(*heads)


def test_qq_bias_host_contract():
    layout.validate_qq_bias(None, 3, torch.device("cpu"))
    layout.validate_qq_bias(torch.empty(3, 5)[:, :3], 3, torch.device("cpu"))
    for bias in (torch.empty(2, 3), torch.empty(3, 2), torch.empty(3, 3).T,
                 torch.empty(3, 3, device="meta")):
        with pytest.raises(ValueError, match="QQ bias"):
            layout.validate_qq_bias(bias, 3, torch.device("cpu"))
