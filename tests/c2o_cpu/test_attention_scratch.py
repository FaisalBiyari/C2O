# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensor tests of the actual split-KV packed scratch contract."""

import importlib.util
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "c2o_attention", Path(__file__).resolve().parents[2] / "vllm/c2o_attention.py"
)
assert SPEC is not None and SPEC.loader is not None
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


def tensors(segments=16, rows=4):
    q = torch.empty((3, 2, 48), dtype=torch.bfloat16)
    k = torch.empty((2, 16, 1, 48), dtype=q.dtype)
    v = torch.empty_like(k)
    out = torch.empty_like(q)
    partial = torch.empty((rows, 2, segments, 64), dtype=torch.float32)
    maximum = torch.empty((rows, 2, segments), dtype=torch.float32)
    expsum = torch.empty_like(maximum)
    return [q, k, v, out, partial, maximum, expsum, segments, 64]


@pytest.mark.parametrize("segments", [16, 64, 256, 1024])
def test_valid_packed_scratch(segments):
    assert policy.split_k_scratch_compatible(*tensors(segments))


@pytest.mark.parametrize("case", [
    "short_rows", "partial_rows", "scalar_rows", "wrong_heads", "wrong_segments",
    "wrong_pad", "bad_dtype", "noncontiguous", "wrong_device", "scalar_alias",
    "partial_alias", "operand_alias", "zero_segments", "nonpow2_segments",
    "too_many_segments", "nonpow2_pad", "too_small_pad", "empty_query",
])
def test_invalid_scratch(case):
    args = tensors()
    q, k, v, out, partial, maximum, expsum, segments, pad = args
    if case == "short_rows":
        args = tensors(rows=2)
    elif case == "partial_rows":
        args[4] = partial[:2]
    elif case == "scalar_rows":
        args[6] = expsum[:2]
    elif case == "wrong_heads":
        args[4] = partial[:, :1]
    elif case == "wrong_segments":
        args[5] = maximum[:, :, :8]
    elif case == "wrong_pad":
        args[4] = partial[..., :32]
    elif case == "bad_dtype":
        args[6] = expsum.to(torch.float16)
    elif case == "noncontiguous":
        args[6] = torch.empty((4, 16, 2)).transpose(1, 2)
    elif case == "wrong_device":
        args[5] = torch.empty_like(maximum, device="meta")
    elif case == "scalar_alias":
        args[6] = maximum
    elif case == "partial_alias":
        args[5] = partial.view(-1)[:maximum.numel()].view_as(maximum)
    elif case == "operand_alias":
        args[3] = partial.view(-1)[:q.numel()].view_as(q)
    elif case == "zero_segments":
        args[7] = 0
    elif case == "nonpow2_segments":
        args[7] = 12
    elif case == "too_many_segments":
        args[7] = 2048
    elif case == "nonpow2_pad":
        args[8] = 96
    elif case == "too_small_pad":
        args[8] = 32
    elif case == "empty_query":
        args[0] = q[:0]
    assert not policy.split_k_scratch_compatible(*args)


def test_disjoint_scratch_arena_views():
    args = tensors()
    partial, maximum, expsum = args[4:7]
    p, m = partial.numel(), maximum.numel()
    arena = torch.empty(p + 2 * m)
    args[4:7] = [arena[:p].view_as(partial),
                 arena[p:p + m].view_as(maximum),
                 arena[p + m:].view_as(expsum)]
    assert policy.split_k_scratch_compatible(*args)


@pytest.mark.parametrize("value_head_size,pad", [(24, 32), (96, 128), (128, 128)])
def test_diffkv_layout_uses_value_not_query_head_size(value_head_size, pad):
    args = tensors()
    q, _, _, _, _, maximum, _, _, _ = args
    args[2] = torch.empty((2, 16, 1, value_head_size), dtype=q.dtype)
    args[3] = torch.empty((3, 2, value_head_size), dtype=q.dtype)
    args[4] = torch.empty((*maximum.shape, pad))
    args[8] = pad
    assert policy.split_k_scratch_compatible(*args)


def test_mismatched_output_token_or_head_count():
    for shape in ((2, 2, 48), (3, 1, 48)):
        args = tensors()
        args[3] = torch.empty(shape, dtype=args[0].dtype)
        assert not policy.split_k_scratch_compatible(*args)
