# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Conservative host eligibility for the native quantized GEMM contracts."""

from functools import lru_cache

import torch

FP8_ARCHS = frozenset(("gfx942", "gfx950", "gfx1170", "gfx1171", "gfx1200", "gfx1201"))
RDNA_ARCHS = frozenset(("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1170", "gfx1171", "gfx1200", "gfx1201"))
HALF_TYPES = (torch.float16, torch.bfloat16)
LIMIT = 2**31 - 1


@lru_cache(maxsize=32)
def _arch(index: int) -> str:
    return getattr(torch.cuda.get_device_properties(index), "gcnArchName", "").split(":", 1)[0]


def native_arch(device: torch.device) -> str:
    if torch.version.hip is None or device.type != "cuda" or device.index is None:
        return ""
    return _arch(device.index)


def _extent(rows: int, cols: int, stride: int) -> bool:
    return rows > 0 and cols > 0 and cols <= stride <= LIMIT and rows <= LIMIT // stride


def _geometry(m, k, n, width, ws, xs, cu, max_n):
    return (0 < n <= max_n and 0 < k <= LIMIT - 8192 and 0 < cu <= LIMIT // 256
            and _extent(m, width, ws) and _extent(n, k, xs) and _extent(n, m, m)
            and m <= LIMIT - cu * 128 - 64)


def _aligned(tensor, width):
    ptr = tensor.data_ptr()
    return ptr != 0 and ptr % width == 0


def _bias_ok(bias, device, dtype, n, m, *, vector_only=False):
    if bias is None:
        return True
    if bias.device != device or bias.dtype != dtype or not bias.is_contiguous():
        return False
    if vector_only:
        return bias.ndim == 1 and bias.shape[0] == m
    return ((bias.ndim == 1 and bias.shape[0] in (1, m)) or
            (bias.ndim == 2 and bias.shape[0] in (1, n) and bias.shape[1] in (1, m)))


def fp8_native_cu_count(x, w, out_dtype, xs, ws, bias):
    if (x.ndim != 2 or w.ndim != 2 or x.device != w.device or
            out_dtype not in HALF_TYPES or x.dtype != w.dtype):
        return None
    n, k = x.shape
    m, wk = w.shape
    if not (0 < n <= 4 and k == wk and k % 16 == 0 and m % 16 == 0):
        return None
    arch = native_arch(x.device)
    if arch not in FP8_ARCHS:
        return None
    dtype = torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn
    if (x.dtype != dtype or x.stride(1) != 1 or w.stride(1) != 1 or
            x.stride(0) % 16 or w.stride(0) % 16 or
            not _aligned(x, 16) or not _aligned(w, 16) or
            not _bias_ok(bias, x.device, out_dtype, n, m)):
        return None
    if any(s.device != x.device or s.dtype != torch.float32 or s.numel() != 1 or
           not s.is_contiguous() or not _aligned(s, 4) for s in (xs, ws)):
        return None
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units(x.device.index)
    return cu if _geometry(m, k, n, k, w.stride(0), x.stride(0), cu, 4) else None


def swmmac_native_eligible(x, w, bias, cu):
    if (x.ndim != 2 or w.ndim != 2 or x.device != w.device or
            x.dtype != w.dtype or x.dtype not in HALF_TYPES or
            native_arch(x.device) not in ("gfx1200", "gfx1201")):
        return False
    n, k = x.shape
    m, wk = w.shape
    return (5 <= n <= 8 and k == wk and k % 32 == 0 and
            x.is_contiguous() and w.is_contiguous() and
            x.stride() == (k, 1) and w.stride() == (k, 1) and
            _geometry(m, k, n, k, k, k, cu, 8) and
            _aligned(x, 16) and _aligned(w, 16) and
            _bias_ok(bias, x.device, x.dtype, n, m))


def packed_native_eligible(x, w, scales, bias, cu, *, bits, group_size=0, zp=None):
    if (x.ndim != 2 or w.ndim != 2 or x.device != w.device or
            scales.device != x.device or x.dtype not in HALF_TYPES or
            scales.dtype != x.dtype or not x.is_contiguous()):
        return False
    arch = native_arch(x.device)
    if arch not in RDNA_ARCHS:
        return False
    n, k = x.shape
    m, wk = w.shape
    if k <= 0 or k % 16 or x.stride() != (k, 1) or w.stride(1) != 1:
        return False
    row_bytes = w.stride(0) * w.element_size()
    if bits == 4:
        if (w.dtype not in (torch.int8, torch.uint8, torch.int32, torch.uint32) or
                wk * w.element_size() != k // 2 or row_bytes % 4 or
                group_size not in (32, 64, 128) or k % group_size or
                (n > 5 and arch != "gfx1151") or
                (not arch.startswith("gfx115") and k * n > 39321) or
                not _geometry(m, k, n, k // 2, row_bytes, k, cu, 8) or
                not _aligned(w, 4)):
            return False
        groups = k // group_size
        if (scales.shape != (m, groups) or scales.stride(1) != 1 or
                not _extent(m, groups, scales.stride(0))):
            return False
        if zp is not None and (zp.device != x.device or zp.dtype not in (torch.int32, torch.uint32) or
                               m % 8 or zp.shape != (m // 8, groups) or
                               zp.stride() != scales.stride()):
            return False
    elif bits == 8:
        if (w.dtype != torch.int8 or wk != k or row_bytes % 16 or k * n > 32768 or
                not _geometry(m, k, n, k, row_bytes, k, cu, 5) or
                not _aligned(w, 16) or not scales.is_contiguous()):
            return False
        if scales.shape != (m,) and (k % 32 or scales.shape != (m, k // 32)):
            return False
        if n >= 4 and (m + cu * 4 - 1) // (cu * 4) >= 480 and m % 4:
            return False
    else:
        return False
    return _aligned(x, 16) and _bias_ok(bias, x.device, x.dtype, n, m, vector_only=bits == 8)
