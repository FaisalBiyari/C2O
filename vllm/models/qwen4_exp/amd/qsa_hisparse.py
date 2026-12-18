# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16, eager CDNA2 QSA attention backed by the HiSparse host cache."""

from dataclasses import dataclass
from math import lcm
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.kv_cache_interface import AttentionSpec

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from .ops.qsa import qsa_sparse_paged_attention

# Limit each prefill gather to one request and a bounded selection union.
_MAX_PREFILL_ROWS = 540672
_SCRATCH_ALIGNMENT = 1024


def prefill_workspace_bytes(row_width: int) -> int:
    """Conservative scratch and compaction allowance for memory profiling."""
    return _MAX_PREFILL_ROWS * (row_width * 2 + 128) + 64 * 2**20


@dataclass(kw_only=True)
class Qwen4ExpROCmQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill_ranges: tuple[tuple[int, int, int], ...]
    topk_start: int = 0


class Qwen4ExpROCmQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    # H8 (2026-12-18): NEVER (candidate-era fail-closed) raised to
    # UNIFORM_BATCH. The release HiSparse runtime is graph-aware
    # (in_piecewise_cudagraph() fallbacks, side-stream staging, event
    # handling), and the decode path is device-side static-shape triton.
    # Validated under mode=0 (no inductor fusion -> numerically identical
    # to eager) + FULL_DECODE_ONLY capture; T-gate 16/16 is the acceptance
    # gate. See HANDOFF-2026-12-18.md.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_draft_decode_metadata_update = False

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpROCmQSAHiSparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=1
        )
        starts = common_attn_metadata.query_start_loc_cpu.tolist()
        return Qwen4ExpROCmQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common_attn_metadata.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            block_size=self.kv_cache_spec.block_size,
            req_id_per_token=common_attn_metadata.token_to_req_indices(
                self.token_to_req_buffer
            ),
            query_start_loc=common_attn_metadata.query_start_loc,
            prefill_ranges=tuple(
                (req, starts[req], starts[req + 1])
                for req in range(num_decodes, common_attn_metadata.num_reqs)
            ),
        )


def build_index_group(
    vllm_config: VllmConfig,
    topk_width: int,
    row_width: int,
    kv_cache_dtype: str,
    device: torch.device,
) -> HiSparseMLAIndexGroup:
    max_rows = get_sparse_mla_index_group_max_rows(vllm_config)
    logical = torch.empty(
        (max_rows, topk_width), dtype=torch.int32, device=device
    )
    group, _ = SparseMLAIndexGroupBuilder(logical, max_rows).register_layer(
        True, vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype
    )
    assert isinstance(group, HiSparseMLAIndexGroup)
    return group


def selected_cache_rows(
    logical: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Map one request's selected positions to flat rows, masking null pages."""
    pages = logical.clamp_min(0) // block_size
    blocks = block_table[pages.clamp_max(block_table.numel() - 1).long()]
    valid = (logical >= 0) & (pages < block_table.numel()) & (blocks > 0)
    return torch.where(valid, blocks * block_size + logical % block_size, -1)


def compact_selected_rows(
    host_rows: torch.Tensor, device_rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact a bounded union without a data-dependent GPU allocation.

    Preserve every column (including repeat selections); prefer a live device
    copy whenever any reference to a host row has one. Unused entries are -1.
    """
    host = host_rows.flatten()
    device = device_rows.flatten()
    sorted_host, order = host.sort()
    first = torch.ones_like(sorted_host, dtype=torch.bool)
    first[1:] = sorted_host[1:] != sorted_host[:-1]
    unique_index = first.cumsum(0, dtype=torch.int32) - 1
    scatter_index = unique_index.long()
    inverse = torch.empty_like(unique_index)
    inverse.scatter_(0, order, unique_index)
    union_host = torch.full_like(host, -1)
    union_host.scatter_reduce_(
        0, scatter_index, sorted_host, reduce="amax", include_self=True
    )
    union_device = torch.full_like(device, -1)
    union_device.scatter_reduce_(
        0, scatter_index, device[order], reduce="amax", include_self=True
    )
    remap = torch.where(host >= 0, inverse, -1).view_as(host_rows)
    return union_host, union_device, remap


@triton.jit
def _gather_device_rows_kernel(
    source,
    destination,
    row_ids,
    stride_block: tl.constexpr,
    stride_token: tl.constexpr,
    page_size: tl.constexpr,
    num_blocks: tl.constexpr,
    row_width: tl.constexpr,
    width: tl.constexpr,
):
    row = tl.program_id(0)
    src = tl.load(row_ids + row)
    offsets = tl.arange(0, width)
    valid = (src >= 0) & (src // page_size < num_blocks)
    data = tl.load(
        source + (src // page_size).to(tl.int64) * stride_block
        + (src % page_size) * stride_token + offsets,
        mask=valid & (offsets < row_width),
        other=0,
    )
    tl.store(
        destination + row.to(tl.int64) * row_width + offsets,
        data,
        mask=valid & (offsets < row_width),
    )


def gather_selected_prefill(
    cache: HiSparseCacheHandle,
    logical: torch.Tensor,
    request: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather only the selected union into a bounded, token-major BF16 slab."""
    assert cache.host_block_table is not None
    assert cache.view is not None and cache.block_table is not None
    state_indices = cache.runtime.request_state_indices
    assert state_indices is not None
    host_rows = selected_cache_rows(
        logical, cache.host_block_table[request], block_size
    )
    state = state_indices[request].long().view(1)
    device_table = cache.block_table.index_select(0, state.clamp_min(0))[0]
    device_rows = selected_cache_rows(logical, device_table, cache.view.block_size)
    device_rows = torch.where((state >= 0) & (host_rows >= 0), device_rows, -1)
    host, device, remap = compact_selected_rows(host_rows, device_rows)
    # Static upper bound avoids synchronization on the compacted union length.
    alignment = lcm(block_size, _SCRATCH_ALIGNMENT)
    capacity = triton.cdiv(host.numel(), alignment) * alignment
    assert capacity % block_size == 0 and capacity <= _MAX_PREFILL_ROWS
    runtime = cache.runtime
    staged = torch.empty(
        (capacity // block_size, block_size, runtime.row_width),
        dtype=runtime.kv_dtype,
        device=logical.device,
    )
    src = cache.view.cache
    _gather_device_rows_kernel[(host.numel(),)](
        src,
        staged,
        device,
        src.stride(0),
        src.stride(1),
        src.shape[1],
        src.shape[0],
        runtime.row_width,
        triton.next_power_of_2(runtime.row_width),
    )
    dst = torch.arange(host.numel(), device=logical.device, dtype=torch.int32)
    runtime.cache_ops.hisparse_gather_plan(
        runtime.host_cache,
        staged,
        host.view(1, -1),
        dst.view(1, -1),
        ((host >= 0) & (device < 0)).int().view(1, -1),
    )
    return staged, remap


def run_hisparse_attention(
    group: HiSparseMLAIndexGroup,
    query: torch.Tensor,
    logical: torch.Tensor,
    metadata: Qwen4ExpROCmQSAHiSparseMetadata,
    output: torch.Tensor,
    num_kv_heads: int,
) -> None:
    cache = group.cache(0)
    num_tokens = metadata.num_actual_tokens
    decodes = metadata.num_decode_tokens
    req_ids = metadata.req_id_per_token[:num_tokens]
    assert cache.view is not None and cache.block_table is not None
    state_indices = cache.runtime.request_state_indices
    assert state_indices is not None

    def attend(
        rows: torch.Tensor,
        indices: torch.Tensor,
        table: torch.Tensor,
        token_to_req: torch.Tensor,
        lo: int,
        hi: int,
        *,
        physical: bool = False,
    ) -> None:
        kv = rows.unflatten(-1, (num_kv_heads, 2 * query.shape[-1]))
        keys, values = kv.split(query.shape[-1], dim=-1)
        qsa_sparse_paged_attention(
            query[lo:hi],
            keys,
            values,
            indices,
            table,
            token_to_req,
            output[lo:hi],
            physical_block_stride=(
                rows.stride(0) // rows.shape[-1] if physical else None
            ),
        )

    if cache.all_context_pages_on_device and decodes < num_tokens:
        attend(
            cache.view.cache, logical, cache.block_table,
            state_indices[req_ids.long()], 0, num_tokens
        )
        return

    if decodes:
        topk = group.logical_topk_indices[:decodes]
        topk.copy_(logical[:decodes])
        group.set_logical_topk_ready(0)
        physical = group.convert_logical_to_physical_topk(
            0, topk, metadata, block_stride_rows=None, return_valid_counts=False
        )
        assert isinstance(physical, torch.Tensor)
        attend(
            group.physical_kv_cache(0), physical, metadata.block_table,
            req_ids[:decodes], 0, decodes, physical=True
        )

    # Chunk each request separately, never allocate the combined histories.
    # Each chunk's scratch bound is independent of context length and C.
    alignment = lcm(metadata.block_size, _SCRATCH_ALIGNMENT)
    max_chunk = (_MAX_PREFILL_ROWS // alignment * alignment) // logical.shape[1]
    if max_chunk < 1:
        raise ValueError("QSA selection exceeds the bounded prefill workspace")
    for request, start, end in metadata.prefill_ranges:
        for lo in range(start, end, max_chunk):
            hi = min(lo + max_chunk, end)
            staged, remap = gather_selected_prefill(
                cache, logical[lo:hi], request, metadata.block_size
            )
            attend(
                staged,
                remap,
                metadata.block_table,
                req_ids[lo:hi],
                lo,
                hi,
                physical=True,
            )
            # Release the previous slab before allocating the next one.
            del staged, remap
