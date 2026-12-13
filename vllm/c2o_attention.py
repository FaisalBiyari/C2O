# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only split-KV scratch validation for the flat-pointer attention ABI."""

import torch


def split_k_scratch_compatible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
    maximum: torch.Tensor,
    expsum: torch.Tensor,
    segments: int,
    padded_head_size: int,
) -> bool:
    """Check the original packed scratch layout before any segment re-view.

    No allocation, tensor-value read or device synchronization. Scratch is
    writable; conservatively reject shared storage with live operands.
    """
    if (
        q.ndim != 3
        or q.shape[0] <= 0
        or q.shape[1] <= 0
        or out.ndim != 3
        or out.shape[:2] != q.shape[:2]
        or out.shape[2] <= 0
        or type(segments) is not int
        or segments <= 0
        or segments > 1024
        or segments & (segments - 1)
        or padded_head_size < out.shape[2]
        or padded_head_size <= 0
        or padded_head_size & (padded_head_size - 1)
        # Triton's reducer forms a [segments, padded_head_size] tensor.
        or segments * padded_head_size > 2**20
        # Several inner offset expressions use int32 before the row term
        # is widened to int64.
        or q.shape[1] * segments * padded_head_size >= 2**31
        or maximum.ndim != 3
    ):
        return False
    rows = maximum.shape[0]
    scalar_shape = (rows, q.shape[1], segments)
    if (
        rows < q.shape[0]
        or tuple(maximum.shape) != scalar_shape
        or tuple(expsum.shape) != scalar_shape
        or tuple(partial.shape) != (*scalar_shape, padded_head_size)
    ):
        return False
    scratch = (partial, maximum, expsum)
    if any(
        tensor.device != q.device
        or tensor.dtype != torch.float32
        or not tensor.is_contiguous()
        for tensor in scratch
    ):
        return False
    # The kernels use dense flat pointer arithmetic. Check actual byte
    # ranges for scratch, allowing disjoint contiguous views of one arena.
    ranges = sorted(
        (tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * 4)
        for tensor in scratch
    )
    if any(start <= 0 or end <= start for start, end in ranges):
        return False
    if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
        return False
    # Inputs may be strided views. Their full storage range is a safe
    # conservative bound; reject scratch that could overwrite any of it.
    for tensor in (q, k, v, out):
        if tensor.device != q.device:
            return False
        storage = tensor.untyped_storage()
        start = storage.data_ptr()
        end = start + storage.nbytes()
        if any(lo < end and start < hi for lo, hi in ranges):
            return False
    return True
