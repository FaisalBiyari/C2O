"""C2O v0.0.9-conc -- per-(shape, M) GEMM backend dispatch for decode M=1..5.

Graph-captured microbench 11-20 (gemm_sweep2.py; MI250X gfx90a; TP8 rank-0
shapes from the Qwen3.8-27B checkpoint; pure kernel time, no CPU dispatch):
at M>=2 the best backend differs per shape.

  "pad" = v0.0.8 path (row-pad n=3/5, else raw wvSplitK)
  "wvK" = raw wvSplitK (skips the PAD copy+slice where it costs more than it
          saves -- qkv/gate_up/in_qkvz at M=3)
  "mm"  = torch.nn.functional.linear (hipBLASLt; M-flat, no n=3 cliff)

Freq-weighted capture totals over all 305 GEMMs/step (us -> ms):
  M=1: 10.00 ms (all wvSplitK n=1 = the M=1 floor; unchanged)
  M=2: 12.00 ms (v0.0.8) -> 10.69 ms (this table)  -1.31 ms/step
  M=3: 13.44 ms (v0.0.8) -> 11.67 ms (this table)  -1.77 ms/step
  M=4: 13.64 ms (v0.0.8) -> 13.15 ms (this table)  -0.49 ms/step

Env gate: C2O_SMALLM_DISPATCH=1 (default 0 = v0.0.8 behavior, zero change).
C2O_SMALLM_VERBOSE=1 logs the first call per (N, k, n).
"""
import os

ENABLED = os.environ.get("C2O_SMALLM_DISPATCH", "0") == "1"
_FORCE_MM = os.environ.get("C2O_FORCE_MM", "0") == "1"  # 11-21: force all-mm (TunableOp-tuned hipBLASLt)
_VERBOSE = os.environ.get("C2O_SMALLM_VERBOSE", "0") == "1"

# (N, K) -> {rows: backend}; missing entries -> "pad" (v0.0.8 path).
# TP8 rank-0, Qwen3.8-27B per-step freq: qkv 16, o 16, in_qkvz 48, in_ba 48,
# gdn_out 48, gate_up 64, down 64, lm_head 1 (o and gdn_out share (5120, 768)).
_TABLE = {
    (1792, 5120): {2: "wvK", 3: "wvK", 4: "wvK"},   # qkv: PAD copy > cliff gain
    (5120, 768):  {2: "mm",  4: "mm"},              # o / gdn_out (same shape)
    (2048, 5120): {2: "wvK", 3: "wvK", 4: "wvK"},   # in_qkvz
    (12, 5120):   {3: "wvK"},                       # in_ba
    (5120, 2176): {2: "mm",  4: "wvK"},             # down
    (4352, 5120): {2: "wvK", 3: "wvK", 4: "mm"},    # gate_up
    (31040, 5120): {2: "mm"},                       # lm_head (n=3,4 keep v0.0.8)
}
_logseen = set()
_mmseen = set()   # instrumentation: first-call layout logging (C2O-MM)


def backend_for(n, k, N):
    """Return "pad" (v0.0.8 path), "wvK" (raw wvSplitK) or "mm" (hipBLASLt)."""
    if not ENABLED:
        return "pad"
    if _FORCE_MM and n >= 2:
        return "mm"
    if n <= 1:
        return "pad"
    from vllm.model_executor import c2o_smm as _cs
    if _cs.has_entry(N, k, n):
        return "tri"
    t = _TABLE.get((N, k))
    if t is None:
        return "pad"
    b = t.get(n, "pad")
    if _VERBOSE and (N, k, n) not in _logseen:
        _logseen.add((N, k, n))
        print(f"[C2O-SMALLM] first-call N={N} k={k} n={n} -> {b}", flush=True)
    return b
