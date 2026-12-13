# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host geometry checks for the unified attention query grouping."""


def gqa_group_size(q_heads: int, k_heads: int, v_heads: int, out_heads: int) -> int:
    if (q_heads <= 0 or k_heads <= 0 or k_heads != v_heads
            or q_heads != out_heads or q_heads % k_heads):
        raise ValueError("Attention requires positive, evenly grouped Q/K/V/output heads")
    return q_heads // k_heads


def validate_qq_bias(bias, max_query_len: int, device) -> None:
    if bias is not None and (
        bias.ndim != 2 or bias.shape[0] < max_query_len
        or bias.shape[1] < max_query_len or bias.stride(1) != 1
        or bias.stride(0) < bias.shape[1] or bias.device != device
    ):
        raise ValueError("QQ bias must cover the query matrix with unit column stride")
