# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operand and device guards shared by the C2O GEMM entry points."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
def _is_gfx90a(device_index: int) -> bool:
    # Cache only immutable device metadata, never GPU tensor storage.
    props = torch.cuda.get_device_properties(device_index)
    arch = getattr(props, "gcnArchName", "")
    return isinstance(arch, str) and arch.split(":", 1)[0] == "gfx90a"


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
    index = x.device.index
    # Triton launches on the current device/stream. Decline rather than
    # implicitly switching a caller's device or mixing GPU architectures.
    return (
        index is not None
        and index == torch.cuda.current_device()
        and _is_gfx90a(index)
    )
