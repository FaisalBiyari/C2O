"""C2O v0.0.3-gemm — Triton M=1 GEMV fast path for CDNA2 (gfx90a / MI250X GCD).

Env gate: C2O_GEMV=1 enables the Triton path for eligible decode GEMMs
(M=1, bf16, contiguous, K % BLOCK_K == 0, N % N_TILE == 0). Every other
call falls back to the stock ROCm GEMM (hipBLASLt wvSplitK / F.linear).

Source of the tuned configs: gemv-microbench.py sweep, 2026-11-15
(8xMI250X host, graph-captured, L2-cold per batch, DPM-ramped):
  step total 14.34 ms (wvSplitK) -> 6.06 ms (Triton), 2.37x at 1.11 TB/s.
Winner pattern: small N_TILE (2-16) + high CTA count (104 CUs streaming).

In-server gain vs the in-server wvSplitK baseline (5.79 ms/step @240K) is
UNPROVEN by the microbench alone — the 240K E2E bench is the arbiter.
"""
import os

import torch
import triton
import triton.language as tl

_K = 5120  # hidden_size for Qwen3_5-27B (only model this tree targets)


@triton.jit
def _c2o_gemv_kernel(
    x_ptr, w_ptr, y_ptr, K,
    N_TILE: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * N_TILE + tl.arange(0, N_TILE)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((N_TILE,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptr + k0 + offs_k)
        w = tl.load(w_ptr + rows[:, None].to(tl.int64) * K + k0 + offs_k[None, :])
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    tl.store(y_ptr + rows, acc.to(tl.bfloat16))


# per-N configs from the 2026-11-15 microbench (MI250X GCD, K=5120)
_CFGS = {
    4352: (64, 256, 8),   # gate_up (gate+up fused, all 64 layers)
    2176: (32, 256, 4),   # down_proj (all 64 layers)
    3584: (32, 256, 4),   # qkv full-attention (16 layers)
    1280: (16, 256, 4),   # GDN in_proj_qkv (48 layers)
    768: (16, 256, 4),    # O proj / GDN in_proj_z / GDN out_proj
    31040: (128, 256, 8), # lm_head (vocab-parallel shard)
    6: (2, 512, 2),       # GDN in_proj_a / in_proj_b
}
_DEFAULT = (8, 256, 4)
_ENABLED = os.environ.get("C2O_GEMV", "0") == "1"


def gemv_fast_path(x: torch.Tensor, weight: torch.Tensor):
    """(1, K) @ (N, K)^T -> (1, N) bf16. Returns None when ineligible
    (any guard fails) so the caller falls back to the stock GEMM."""
    if not _ENABLED:
        return None
    if x.dim() != 2 or x.shape[0] != 1:
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if not x.is_contiguous() or not weight.is_contiguous():
        return None
    n, k = weight.shape
    n_tile, block_k, warps = _CFGS.get(n, _DEFAULT)
    if n % n_tile or k % block_k:
        return None
    y = torch.empty(1, n, dtype=torch.bfloat16, device=weight.device)
    _c2o_gemv_kernel[(n // n_tile,)](
        x, weight, y, k, N_TILE=n_tile, BLOCK_K=block_k, num_warps=warps
    )
    return y
