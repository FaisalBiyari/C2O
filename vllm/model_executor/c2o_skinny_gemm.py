"""C2O v0.0.8 — Triton skinny GEMM (M=2..8), gfx90a. HYBRID v2.

Env gate: C2O_SKINNY_GEMM=1 (default 0 = stock pad path). When active,
only the (N,K) shapes where the v2 kernel BEATS wvSplitK M4 (measured
11-19, /tmp/skinny_sweep_v2.log, microbench validated within 0.4% against
the in-server GEMM total) run Triton at native row count (no padding);
all other shapes return None -> wvSplitK row-pad path handles them.

Per-shape microbench (M=4, CU=104, MI250X GCD):
  17408x5120 (gate, x65/round): wvS 167.5u -> 161.6u (1103 GB/s)  WIN
   5120x8704 (down, x65):       wvS 119.2u -> 100.2u ( 890 GB/s)  WIN
  124160x5120 (lm_head, x2):    wvS 1061.8u -> 913.4u (1392 GB/s) WIN
   2560x10240 (MTP fc, x1):     wvS 93.0u  ->  86.6u ( 606 GB/s)  WIN
   5120x3072 (o/out, x65):      wvS 46.7u  ->  60.6u  LOSE -> wvS
   8192x5120 (GDN qkvz, x48):   wvS 88.3u  ->  99.8u  LOSE -> wvS
   7168x5120 (fa qkv, x17):     wvS 84.0u  ->  97.4u  LOSE -> wvS
    48x5120 (GDN ba, x48):      launch-latency, wvS wins
weighted: all-Triton 30.34 vs wvS 30.59 ms (wash); hybrid expected
+1..1.5 ms/round microbench, launch-gap dependent. IN-SERVER IS THE
ARBITER (11-15 lesson: 4 prior microbench->in-server non-transfers).
"""
import os

import torch
import triton
import triton.language as tl

_BM = 16  # M padded to 16 for MFMA (M<=8 rows masked)


@triton.jit
def _c2o_skinny_kernel(
    x_ptr, w_ptr, y_ptr, N, K,
    M,
    NT: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
):
    # y[m, n] = sum_k x[m, k] * w[n, k];  x (M,K) bf16, w (N,K) bf16 row-major
    pid = tl.program_id(0)
    rows = pid * NT + tl.arange(0, NT)
    k = tl.arange(0, BK)
    m = tl.arange(0, BM)
    acc = tl.zeros((NT, BM), dtype=tl.float32)
    for k0 in range(0, K, BK):
        w = tl.load(w_ptr + rows[:, None] * K + k0 + k[None, :])   # (NT, BK)
        xT = tl.load(
            x_ptr + m[None, :] * K + k0 + k[:, None],
            mask=m[None, :] < M, other=0.0,
        )                                                          # (BK, BM)
        acc += tl.dot(w, xT)
    tl.store(
        y_ptr + m[None, :] * N + rows[:, None],
        acc.to(tl.bfloat16), mask=m[None, :] < M,
    )


# (N, K) -> (NT, BK, warps, stages). WINNING shapes only (see module doc).
_CFGS = {
    (17408, 5120): (64, 256, 4, 2),   # gate_up
    (5120, 8704): (64, 256, 4, 2),    # down
    (2560, 10240): (64, 256, 4, 2),   # MTP fc
    (124160, 5120): (64, 128, 4, 3),  # lm_head
}
_ENABLED = os.environ.get("C2O_SKINNY_GEMM", "0") == "1"


def skinny_gemm(x: torch.Tensor, weight: torch.Tensor):
    """(M, K) @ (N, K)^T -> (M, N) bf16, M in 2..8. None when ineligible
    (env off, M out of range, dtype/contiguity, or (N,K) not in the winning
    table) so the caller runs the wvSplitK row-pad path unchanged."""
    if not _ENABLED:
        return None
    if x.dim() != 2 or weight.dim() != 2:
        return None
    m, k = x.shape
    if not (2 <= m <= 8):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    n = weight.shape[0]
    if weight.shape[1] != k:
        return None
    cfg = _CFGS.get((n, k))
    if cfg is None:
        return None
    nt, bk, warps, stages = cfg
    if n % nt or k % bk:
        return None
    y = torch.empty(m, n, dtype=torch.bfloat16, device=weight.device)
    _c2o_skinny_kernel[(n // nt,)](
        x, weight, y, n, k, m, NT=nt, BK=bk, BM=_BM,
        num_warps=warps, num_stages=stages,
    )
    return y
