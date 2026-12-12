# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operand and device guards shared by the C2O GEMM entry points."""

import torch

from vllm.c2o_device import c2o_is_gfx90a


def c2o_aligned(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Native vector loads require 16-byte-aligned operand base addresses."""
    return x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0


def c2o_gemm_eligible(
    x: torch.Tensor, weight: torch.Tensor, *, bf16_only: bool = False
) -> bool:
    if (
        torch.version.hip is None
        or not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.dim() != 2
        or weight.dim() != 2
        or x.dtype != weight.dtype
        or x.dtype not in (torch.float16, torch.bfloat16)
        or (bf16_only and x.dtype != torch.bfloat16)
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return False
    m, k = x.shape
    n, wk = weight.shape
    if min(m, n, k) <= 0 or k != wk:
        return False
    # The historical skinny and split-K kernels use int32 element offsets.
    if max(m * k, n * k, m * n) >= 2**31:
        return False
    # Contiguous offset views may still have unaligned base pointers.
    return c2o_is_gfx90a(x.device, require_current=True) and c2o_aligned(x, weight)
