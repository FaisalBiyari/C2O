# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute the actual Triton helper bodies with CPU tensor test doubles.

This tests arithmetic and masking only, not Triton lowering or GPU execution.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SOURCE = (Path(__file__).resolve().parents[2]
          / "vllm/v1/attention/ops/triton_attention_helpers.py")
NAMES = ("cdiv_fn", "split_k_segment_layout", "load_physical_blocks",
         "split_k_reduce_weights", "split_k_reduce_output")


@pytest.fixture
def helpers():
    table = torch.tensor([99, 17, 23], dtype=torch.int32)
    reads = []

    def load(indices, *, mask, other):
        # An unmasked out-of-range index raises before a value is returned.
        reads.extend(indices[mask].tolist())
        result = torch.full_like(indices, other, dtype=table.dtype)
        result[mask] = table[indices[mask]]
        return result

    tl = SimpleNamespace(
        constexpr=None, int64=torch.int64,
        maximum=lambda x, y: torch.maximum(torch.as_tensor(x), torch.as_tensor(y)),
        where=torch.where, max=torch.max, exp=torch.exp, sum=torch.sum, load=load,
    )
    body = [node for node in ast.parse(SOURCE.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in NAMES]
    assert {node.name for node in body} == set(NAMES)
    for node in body:
        node.decorator_list = []
    env = {"tl": tl}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), env)
    return SimpleNamespace(**{name: env[name] for name in NAMES}, reads=reads)


@pytest.mark.parametrize("seq_len,window,tile,segments", [
    (0, 0, 16, 256), (-1, 0, 16, 16), (0, 512, 16, 256),
    (1, 0, 16, 256), (17, 0, 16, 256), (262144, 0, 16, 256),
    (262145, 512, 16, 256), (511, 512, 32, 16),
    (2**31 - 1, 0, 16, 1024), (2**31 - 1, 512, 16, 256),
])
def test_segment_layout(helpers, seq_len, window, tile, segments):
    base, span, active = helpers.split_k_segment_layout(
        torch.tensor(seq_len, dtype=torch.int32), segments, window, tile, bool(window)
    )
    length = max(seq_len, 0)
    expected_base = max(length - window, 0) // tile if window else 0
    tiles = (length + tile - 1) // tile - expected_base
    expected_span = max(1, (tiles + segments - 1) // segments)
    assert (int(base), int(span), int(active)) == (
        expected_base, expected_span, (tiles + expected_span - 1) // expected_span
    )
    assert 0 <= active <= segments


@pytest.mark.parametrize("length,tile", [(1, 32), (17, 64), (32, 64)])
def test_partial_tile_does_not_read_next_page(helpers, length, tile):
    offsets = torch.arange(tile)
    mask = offsets < length
    result = helpers.load_physical_blocks(0, 1, offsets, 16, mask)
    assert result[~mask].eq(0).all()
    assert helpers.reads == (1 + offsets[mask] // 16).tolist()
    assert result[mask].eq(torch.where(offsets[mask] < 16, 17, 23)).all()


def reduce(helpers, maxima, sums, partial, active):
    valid, scale, total = helpers.split_k_reduce_weights(
        torch.tensor(active), torch.tensor(maxima), torch.tensor(sums)
    )
    # Mirrors the actual reducer's masked partial-output load.
    partial = torch.where(valid[:, None], torch.tensor(partial), 0.0)
    return helpers.split_k_reduce_output(partial, scale, total), valid


def test_empty_or_unwritten_partials_do_not_poison_valid_output(helpers):
    out, valid = reduce(helpers, [0., -float("inf"), 9., 10.], [2., 1., 0., 1.],
                        [[4., 8.], [float("nan"), float("inf")],
                         [float("nan"), float("nan")], [float("nan"), 0.]],
                        [True, True, True, False])
    assert valid.tolist() == [True, False, False, False]
    torch.testing.assert_close(out, torch.tensor([2., 4.]))


def test_all_empty_returns_zero(helpers):
    out, valid = reduce(helpers, [-float("inf"), -float("inf")], [1., 0.],
                        [[float("nan"), 1.], [3., float("inf")]], [True, True])
    assert not valid.any()
    assert out.eq(0).all()


def test_stable_reduction_matches_float64_reference(helpers):
    maxima = [1000., 998., 999., -float("inf")]
    sums = [3., 2., 4., 1.]
    partial = [[1., 2.], [3., 4.], [5., 6.], [float("nan"), 0.]]
    out, _ = reduce(helpers, maxima, sums, partial, [True] * 4)
    weights = torch.exp(torch.tensor(maxima[:3], dtype=torch.float64) - 1000)
    expected = ((torch.tensor(partial[:3], dtype=torch.float64) * weights[:, None]).sum(0)
                / (weights * torch.tensor(sums[:3])).sum()).float()
    torch.testing.assert_close(out, expected)


def test_active_nan_is_not_silently_dropped(helpers):
    out, valid = reduce(helpers, [0., 1.], [1., float("nan")],
                        [[1., 2.], [3., 4.]], [True, True])
    assert valid.all()
    assert out.isnan().all()
