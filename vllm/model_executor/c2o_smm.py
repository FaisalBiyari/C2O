"""C2O v0.0.9-conc S2 -- Triton small-M (M<=4) GEMM backend.

Target: M=2/3/4 GEMMs at the M=1 weight-read floor (one read of the weight
per CTA grid; fp32 atomics for K-splits). Config table per (N, K) -> {M:
(BLOCK_N, BLOCK_K, K_SPLITS)} chosen by the 11-21 graph-captured sweep
(smm_kernel.py) against the S1 per-(shape,M) best-of.

Called from rocm_unquantized_gemm_impl when c2o_smallm_dispatch.backend_for
returns "tri" (i.e. C2O_SMALLM_DISPATCH=1 and the table covers (N,K,M)).
Default (no table entry / env off): never used -- zero behavior change.
"""
import os

import torch
import triton
import triton.language as tl

from vllm.model_executor.c2o_gemm_utils import c2o_gemm_eligible

ENABLED = os.environ.get("C2O_SMALLM_DISPATCH", "0") == "1"

# Filled by the 11-21 graph-captured sweep (smm_kernel.py), cells where the
# Triton kernel strictly beats the S1 best-of (wvSplitK/mm/pad):
#   lm_head 256-261 vs 275-357 us (all M) | gate_up M3 57.9 vs 59.5, M4 58.7 vs 70.9
#   o/gdn_out M3 26.6 vs 28.3, M4 26.4/26.6 vs 26.9/27.0 | in_qkvz M4 40.3 vs 50.7
#   qkv M4 41.1 vs 45.8
# (N, K) -> {M: (BLOCK_N, BLOCK_K, K_SPLITS, num_stages)}
TRI_TABLE = {
    (1792, 5120): {4: (64, 128, 8, 3)},
    (5120, 768):  {3: (64, 128, 1, 3), 4: (64, 128, 1, 3)},
    (2048, 5120): {4: (64, 128, 8, 3)},
    (4352, 5120): {3: (64, 128, 8, 3), 4: (64, 128, 8, 3)},
    (31040, 5120): {2: (64, 128, 4, 3), 3: (64, 128, 4, 3), 4: (64, 128, 4, 3)},
}


def has_entry(N, K, M):
    if not ENABLED or M <= 1:
        return False
    t = TRI_TABLE.get((N, K))
    return t is not None and t.get(M) is not None

_LOGSEEN = set()


@triton.jit
def _smm_kernel(a_ptr, b_ptr, c_ptr, ws_ptr,
                M, N, K,
                sam, sak, sbn, sbk, scm, scn,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                KSPLITS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    K_PER = (K + KSPLITS - 1) // KSPLITS
    k0 = pid_k * K_PER
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[:, None] < N
    mask_nr = offs_n[None, :] < N
    n_iters = (K_PER + BLOCK_K - 1) // BLOCK_K
    for it in range(0, n_iters):
        offs_kg = k0 + it * BLOCK_K + tl.arange(0, BLOCK_K)
        # A partial final tile must not read into the next split's range.
        mk = (offs_kg[None, :] < K) & (offs_kg[None, :] < k0 + K_PER)
        a = tl.load(a_ptr + offs_m[:, None] * sam + offs_kg[None, :] * sak,
                    mask=mask_m & mk, other=0.0)
        b = tl.load(b_ptr + offs_n[:, None] * sbn + offs_kg[None, :] * sbk,
                    mask=mask_n & mk, other=0.0)
        acc += tl.dot(a, tl.trans(b))
    if KSPLITS == 1:
        c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask_m & mask_nr)
    else:
        w_ptrs = ws_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.atomic_add(w_ptrs, acc, mask=mask_m & mask_nr)


def smm_gemm(x, weight):
    """y = x @ weight^T for M<=4. Returns (M, N) bf16 (or None if not covered)."""
    if not ENABLED or not c2o_gemm_eligible(x, weight, bf16_only=True):
        return None
    M, K = x.shape
    N = weight.shape[0]
    cfg = TRI_TABLE.get((N, K))
    if cfg is None:
        return None
    ent = cfg.get(M)
    if ent is None:
        return None
    bn, bk, s, st = ent
    if s > 1:
        # One allocation per invocation, no process-global scratch. In graph
        # capture, torch.zeros records initialization for every replay and
        # the allocator owns the address for that graph's lifetime.
        ws = torch.zeros((M, N), device=x.device, dtype=torch.float32)
        # c_ptr is unused in the compile-time split-K branch.
        _smm_kernel[(triton.cdiv(N, bn), s)](
            x, weight, ws, ws, M, N, K,
            x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
            ws.stride(0), ws.stride(1),
            BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, KSPLITS=s,
            num_warps=4, num_stages=st)
        # Avoid the former extra BF16 allocation and device-to-device copy.
        out = ws.to(torch.bfloat16)
    else:
        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        _smm_kernel[(triton.cdiv(N, bn), 1)](
            x, weight, out, x, M, N, K,
            x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, KSPLITS=1,
            num_warps=4, num_stages=st)
    if os.environ.get("C2O_SMALLM_VERBOSE", "0") == "1" and (N, K, M) not in _LOGSEEN:
        _LOGSEEN.add((N, K, M))
        print(f"[C2O-SMM] first-call N={N} k={K} n={M} -> tri (BN={bn},BK={bk},S={s},st={st})",
              flush=True)
    return out
