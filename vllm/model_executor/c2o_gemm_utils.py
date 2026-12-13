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


def c2o_native_skinny_eligible(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Conservative CDNA2 native contract, including bias broadcast semantics."""
    if not c2o_gemm_eligible(x, weight) or x.shape[1] % 8:
        return False
    # Native wvSplitK indexes bias by modulo rather than checking broadcast
    # compatibility. Use generic linear for all but ordinary vector bias.
    return bias is None or (
        bias.device == x.device
        and bias.dtype == x.dtype
        and bias.dim() == 1
        and bias.shape[0] in (1, weight.shape[0])
        and bias.is_contiguous()
    )


def c2o_valid_cu_count(count: int) -> bool:
    """Bound the signed native stride and the mindiv numerator."""
    return type(count) is int and 0 < count <= (2**31 - 1) // 128


def c2o_native_cu_count_matches(device: torch.device, count: int) -> bool:
    if not c2o_valid_cu_count(count) or device.type != "cuda" or device.index is None:
        return False
    from vllm.utils.platform_utils import num_compute_units

    return count == num_compute_units(device.index)
