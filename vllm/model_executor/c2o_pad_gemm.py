"""C2O v0.0.8 — wvSplitK row-count cliff bypass for CDNA2 (gfx90a / MI250X GCD).

Env gate: C2O_PAD_GEMM=1 (default 0 = stock dispatch, zero behavior change).

Root cause (measured 2026-11-19, profiles/dispatch_bench.py, real 27B TP2
weight shards, CU=104, both direct ops.wvSplitK and the full
torch.ops.vllm.rocm_unquantized_gemm op):

  shape              n=1     n=2     n=3     n=4     n=5     GB/s
  gate (8704x5120)  1061     724     298     977     113
  lm_head (124160x5120) 1175  786     291    1187     116
  down (2560x17408)  1053   1009     946     617     252
  o (2560x6144)       799    774     725     470     223

n=3 (== MTP verify batch K+1 with K=2) runs 3.6-10x slower than n=1/n=4 on
the large-N shapes (q/gate/up/lm_head) that dominate the decode round; n=4
runs at n=1 speed. n=5 is equally pathological. This took MTP K=2 @ TP2
from ~37.5 t/s (no-MTP) to 11.28 t/s (240K: 9.88) — the wvSplitK GEMMs were
223 ms/round of a 244 ms round (kineto trace mtp2-1k-01).

Fix: pad x to the next fast row count via a persistent buffer (3 -> 4 stays
in wvSplitK's fast config; 5 -> 6 falls through to hipBLASLt F.linear at
535-896 GB/s, still 2-5x faster than n=5's 113 GB/s) and slice the output
back to n rows. The pad row(s) are discarded, so they are never zeroed
(reused garbage is fine — GEMM rows are independent and stream ordering
guarantees the buffer is consumed before the next copy); this saves the
per-call FillFunctor overhead (~300 fills/round @1K measured in kineto).

Per-shape note: down/o are already OK at n=3 but slower at n=4 (see table);
the flat pad still wins net per round because gate/up/lm_head dominate.
"""
import os

import torch
import torch.nn.functional as F

_ENABLED = os.environ.get("C2O_PAD_GEMM", "0") == "1"

# slow wvSplitK row count -> pad target
_PAD_TARGETS = {3: 4, 5: 6}

# Optional one-shot shape census (env C2O_SHAPE_CENSUS=<path>): appends
# "<n>\t<K>\t<N>" per handled call, capped. Off by default (zero cost).
_CENSUS_PATH = os.environ.get("C2O_SHAPE_CENSUS")
_CENSUS_N = 0

# Persistent pad buffers, keyed (K, target, dtype, device). The pad row(s) are
# DISCARDED (out[:n]), so they never need zeroing: F.pad's per-call zero-fill
# (FillFunctor, ~4us x ~300/round @1K measured in kineto) is pure overhead.
# Reuse is safe: kernels execute in stream order, so wvSplitK(weight_i, buf)
# fully consumes buf before the next call's copy_ overwrites it.
_PAD_BUFS = {}


def _pad_buf(k: int, target: int, dtype, device) -> torch.Tensor:
    key = (k, target, dtype, device)
    buf = _PAD_BUFS.get(key)
    if buf is None:
        buf = torch.empty((target, k), dtype=dtype, device=device)
        _PAD_BUFS[key] = buf
    return buf


def pad_gemm_fast_path(x, weight, bias, cu_count):
    """(n, K) @ (N, K)^T with n in _PAD_TARGETS, bf16/fp16, contiguous.

    Returns the (n, N) result, or None when ineligible so the caller runs
    the stock dispatch unchanged. Only invoked from the use_wvsplitk branch
    of rocm_unquantized_gemm_impl, so stock non-wvSplitK paths never change.
    """
    if not _ENABLED:
        return None
    if x.dim() != 2:
        return None
    n = x.shape[0]
    target = _PAD_TARGETS.get(n)
    if target is None:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16):
        return None
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    if bias is not None and (bias.dim() != 1 or not bias.is_contiguous()):
        return None
    if _CENSUS_PATH is not None:
        global _CENSUS_N
        _CENSUS_N += 1
        if _CENSUS_N <= 20000:
            with open(_CENSUS_PATH, "a") as _f:
                _f.write("%d\t%d\t%d\n" % (n, x.shape[1], weight.shape[0]))
    # C2O v0.0.8-skinny: native-M Triton skinny GEMM (no padding needed).
    # Env C2O_SKINNY_GEMM=1; when the kernel declines (ineligible shape),
    # fall through to the row-pad path below.
    if bias is None and os.environ.get("C2O_SKINNY_GEMM", "0") == "1":
        from vllm.model_executor.c2o_skinny_gemm import skinny_gemm

        y = skinny_gemm(x, weight)
        if y is not None:
            return y
    buf = _pad_buf(x.shape[1], target, x.dtype, x.device)
    buf[:n].copy_(x)
    if target <= 5:
        from vllm import _custom_ops as ops

        out = ops.wvSplitK(weight, buf, cu_count, bias)
    else:
        out = F.linear(buf, weight, bias)
    return out[:n]
