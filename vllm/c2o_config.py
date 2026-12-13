# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validated C2O tuning settings; no accelerator dependencies."""

import os


def c2o_int_option(
    name: str,
    *,
    default: int | None = None,
    choices: tuple[int, ...] | None = None,
    minimum: int = 1,
    maximum: int = 2**31 - 1,
) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if not minimum <= value <= maximum or (
        choices is not None and value not in choices
    ):
        raise ValueError(
            f"{name}={value} outside supported range/choices: "
            f"{minimum}..{maximum}, {choices}"
        )
    return value


def c2o_segment_count(eligible: bool) -> int:
    """Keep upstream's 16-segment constant independent of the CDNA2 setting."""
    if not eligible:
        return 16
    value = c2o_int_option(
        "C2O_ATTN_SEGMENTS",
        default=256,
        choices=(16, 32, 64, 128, 256, 512, 1024),
    )
    assert value is not None
    return value


def c2o_eager_context_threshold() -> int:
    """Zero disables the optional long-context graph override."""
    threshold = c2o_int_option("C2O_EAGER_LCTX_TOKENS", default=0, minimum=0)
    assert threshold is not None
    return threshold


def c2o_context_requires_eager(max_context: int) -> bool:
    threshold = c2o_eager_context_threshold()
    return threshold > 0 and max_context > threshold


def c2o_scratch_segments(
    eligible: bool, rows: int, heads: int, padded_head_size: int
) -> int:
    """Bound incremental C2O scratch, without reducing the upstream baseline."""
    if not eligible:
        return 16
    if rows < 0 or heads <= 0 or padded_head_size <= 0:
        raise ValueError("Invalid attention scratch dimensions")
    segments = c2o_segment_count(True)
    limit_mib = c2o_int_option(
        "C2O_ATTN_SCRATCH_MAX_MIB", default=128, maximum=4096
    )
    assert limit_mib is not None
    # Three FP32 buffers: partial output, maximum and exponential sum.
    bytes_per_segment = rows * heads * (padded_head_size + 2) * 4
    while segments > 16 and segments * bytes_per_segment > limit_mib * 2**20:
        segments //= 2
    return segments


def c2o_attention_overrides(
    *,
    eligible: bool,
    max_query_len: int,
    use_3d: bool,
    tuned_large_head: bool,
    block_size: int,
    queries_per_kv: int,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Return optional BLOCK_M, tile, warps, stages for a compatible launch."""
    no_override = (None, None, None, None)
    if (
        not eligible
        or max_query_len <= 0
        or queries_per_kv <= 0
        or queries_per_kv & (queries_per_kv - 1)
    ):
        return no_override
    if max_query_len > 1:
        if use_3d or tuned_large_head:
            return no_override
        prefix = "C2O_PREFILL"
        block_m = c2o_int_option(
            "C2O_PREFILL_BLOCKM", choices=(16, 32, 64, 128)
        )
        if block_m is not None and (
            block_m < queries_per_kv or block_m % queries_per_kv
        ):
            raise ValueError("C2O_PREFILL_BLOCKM must contain whole KV query groups")
    else:
        prefix = "C2O_ATTN"
        block_m = None
    tile = None
    # The historical decode tile override affects split-KV only.
    if max_query_len > 1 or use_3d:
        tile = c2o_int_option(f"{prefix}_TILE", choices=(16, 32, 64, 128))
        if tile is not None and (block_size <= 0 or block_size % tile):
            raise ValueError(f"{prefix}_TILE must divide the KV cache block size")
    warps = c2o_int_option(f"{prefix}_WARPS", choices=(1, 2, 4, 8))
    stages = c2o_int_option(f"{prefix}_STAGES", maximum=4)
    return block_m, tile, warps, stages
