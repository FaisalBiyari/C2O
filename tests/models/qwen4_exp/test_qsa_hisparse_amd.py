# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.amd.qsa_hisparse import (
    compact_selected_rows,
    gather_selected_prefill,
    selected_cache_rows,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

requires_rocm = pytest.mark.skipif(
    not current_platform.is_rocm() or not HAS_TRITON,
    reason="ROCm QSA HiSparse kernels required",
)


@pytest.mark.parametrize("page_size", [16, 400, 1024])
def test_selected_cache_rows(page_size):
    logical = torch.tensor(
        [[-1, 0, page_size - 1, page_size, 2 * page_size, 3 * page_size]],
        dtype=torch.int32,
    )
    table = torch.tensor([3, 0, 7], dtype=torch.int32)
    expected = torch.tensor(
        [[-1, 3 * page_size, 4 * page_size - 1, -1, 7 * page_size, -1]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(selected_cache_rows(logical, table, page_size), expected)


def test_compact_rows_preserves_columns_and_prefers_live_copy():
    host = torch.tensor([[19, -1, 17, 19], [17, 32, 19, -1]], dtype=torch.int32)
    device = torch.tensor([[-1, -1, -1, 51], [34, -1, 51, -1]], dtype=torch.int32)
    union, live, remap = compact_selected_rows(host, device)
    assert union.tolist() == [-1, 17, 19, 32, -1, -1, -1, -1]
    assert live.tolist() == [-1, 34, 51, -1, -1, -1, -1, -1]
    assert remap.tolist() == [[2, -1, 1, 2], [1, 3, 2, -1]]
    valid = remap >= 0
    torch.testing.assert_close(union[remap[valid].long()], host[valid])


@requires_rocm
@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("selection_width", [4, 2051])
def test_physical_qsa_matches_logical_paged_qsa(padding, selection_width):
    torch.manual_seed(7)
    page_size, dim = 16, 256
    storage = torch.randn(
        7, page_size + padding, 1, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    keys, values = storage[:, :page_size].split(dim, dim=-1)
    table = torch.tensor([[4, 1, 6], [2, 5, 3]], device="cuda", dtype=torch.int32)
    req_ids = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    positions = torch.tensor(
        [[31, 0, -1, 17], [47, 8, 8, -1], [-1, -1, -1, -1]],
        device="cuda", dtype=torch.int32,
    )
    if selection_width != 4:
        positions = torch.randint(
            0, 48, (3, selection_width), device="cuda", dtype=torch.int32
        )
        positions[:, -3:] = -1
        positions[2].fill_(-1)
    query = torch.randn(3, 3, dim, device="cuda", dtype=torch.bfloat16)
    physical = torch.where(
        positions >= 0,
        table[req_ids.long().unsqueeze(1), positions.clamp_min(0).long() // page_size]
        * (page_size + padding) + positions % page_size,
        -1,
    )
    expected = qsa_sparse_paged_attention(
        query, keys, values, positions, table, req_ids
    )
    result = qsa_sparse_paged_attention(
        query, keys, values, physical, table, req_ids,
        physical_block_stride=page_size + padding,
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(result[2], torch.zeros_like(result[2]))
    # Independent FP32 oracle over every selected logical position.
    for row in range(2):
        selected = positions[row][positions[row] >= 0].long()
        blocks = table[req_ids[row].long(), selected // page_size].long()
        k = keys[blocks, selected % page_size, 0].float()
        v = values[blocks, selected % page_size, 0].float()
        probs = torch.softmax(query[row].float() @ k.T * dim**-0.5, dim=-1)
        torch.testing.assert_close(
            result[row].float(), probs @ v, rtol=2e-2, atol=2e-2
        )


@requires_rocm
def test_bounded_prefill_gather_uses_pinned_host_and_current_device_rows():
    if not hasattr(torch.ops._C_cache_ops, "hisparse_gather_plan"):
        pytest.skip("HiSparse native gather not built")
    page_size, width = 16, 512
    # Values are exact and different on the two sources so a stale host read
    # from a recently updated live device page is detected.
    host = torch.arange(5 * page_size, dtype=torch.float32).to(torch.bfloat16)
    host = host[:, None].expand(-1, width).contiguous().pin_memory()
    device = (
        100 + torch.arange(4 * page_size, device="cuda", dtype=torch.float32)
    ).to(torch.bfloat16).view(4, page_size, 1).expand(-1, -1, width).contiguous()
    logical = torch.tensor(
        [[0, 15, 16, -1, 17, 0]], device="cuda", dtype=torch.int32
    )
    handle = SimpleNamespace(
        host_block_table=torch.tensor([[1, 3]], device="cuda", dtype=torch.int32),
        block_table=torch.tensor([[0, 0], [0, 2]], device="cuda", dtype=torch.int32),
        view=SimpleNamespace(cache=device, block_size=page_size),
        runtime=SimpleNamespace(
            request_state_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
            row_width=width,
            kv_dtype=torch.bfloat16,
            host_cache=host,
            cache_ops=torch.ops._C_cache_ops,
        ),
    )
    staged, indices = gather_selected_prefill(handle, logical, 0, page_size)
    assert staged.numel() == 1024 * width
    assert indices[0, 3] == -1
    selected = staged.view(-1, width)[indices[logical >= 0].long(), 0]
    torch.testing.assert_close(
        selected,
        torch.tensor([16, 31, 132, 133, 16], device="cuda", dtype=torch.bfloat16),
    )


def test_512k_rope_preserves_geometry_and_rejects_wrong_checkpoint():
    from vllm.models.qwen4_exp.amd.hisparse_profile import configure_512k_rope

    config = SimpleNamespace(
        max_position_embeddings=262144,
        rope_parameters={
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
    )
    configure_512k_rope(config)
    assert config.max_position_embeddings == 524288
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["factor"] == 2.0
    assert config.rope_parameters["original_max_position_embeddings"] == 262144
    configure_512k_rope(config)
    config.rope_parameters["rope_theta"] = 10000
    with pytest.raises(ValueError, match="geometry"):
        configure_512k_rope(config)


def test_compact_selected_rows_randomized():
    generator = torch.Generator().manual_seed(2026)
    for shape in ((1, 2051), (3, 2051), (17, 31)):
        host = torch.randint(-1, 500, shape, dtype=torch.int32, generator=generator)
        device = torch.where(host % 3 == 0, host + 1024, -1)
        union, live, remap = compact_selected_rows(host, device)
        mask = host >= 0
        torch.testing.assert_close(union[remap[mask].long()], host[mask])
        torch.testing.assert_close(live[remap[mask].long()], device[mask])
        assert torch.all(remap[~mask] == -1)


@requires_rocm
def test_physical_qsa_attention_operator_graph_replay():
    """Operator-only graph probe, not a full-model graph qualification."""
    torch.manual_seed(13)
    dim, page_size = 256, 16
    q = torch.randn(3, 3, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(5, page_size, 1, dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    indices = torch.randint(0, 5 * page_size, (3, 2051), device="cuda",
                            dtype=torch.int32)
    indices[:, -3:] = -1
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    reqs = torch.zeros(3, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def run():
        return qsa_sparse_paged_attention(
            q, k, v, indices, table, reqs, out, physical_block_stride=page_size
        )

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        q.normal_()
        indices[:, :2048].random_(0, 5 * page_size)
        graph.replay()
        actual = out.clone()
        expected = run()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qsa_layer_type_normalization_accepts_checkpoint_naming():
    """The real Flash Next checkpoint uses full_attention for its QSA layers."""
    from vllm.models.qwen4_exp.amd.model import _qsa_layer_type

    assert _qsa_layer_type("full_attention") == "indexed_attention"
    assert _qsa_layer_type("indexed_attention") == "indexed_attention"
    assert _qsa_layer_type("linear_attention") == "linear_attention"

    # checkpoint layout: 48 layers, full_attention every 4th (12 QSA layers)
    layer_types = [
        "full_attention" if i % 4 == 3 else "linear_attention" for i in range(48)
    ]
    assert sum(1 for lt in layer_types if lt in ("indexed_attention", "full_attention")) == 12
