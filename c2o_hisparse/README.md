# c2o_hisparse — the fully-custom C2O HiSparse engine

C2O's own **stage6/7/8** sparse-attention + host-pool engine. The engine that
qualified the **C32 x 524,288 MTP:2** regime on 8x gfx90a GCDs (MI250X).

Two HiSparse implementations exist in this repo; **both ship**:

- **Mainline (default):** native vLLM `vllm/v1/hisparse/` — modified to support
  CDNA2 gfx90a (see the v0.13.0 release notes). Unchanged by this directory.
- **`c2o_hisparse` (this directory):** the fully-custom engine above — the
  pre-port line, revived as a first-class vendored product.

## Layout

- `source/` — the engine: stage-era `qwen4_exp` model package (incl.
  `amd/ops/stage7_*` / `stage8*` custom ops), `capacity_runtime.py` (stage12
  paired-NUMA arena planner), `stage11c_rope_fix.py` (dual target/MTP 524K
  override), `libstage6.so` + `residency.cpp` (native residency engine),
  workload JSONs (`capacity-config.json`, `ple-reference.json`,
  `STAGE121_FINALIZE_PASS.json` = the qualification receipt)
- `launch/launch-c2o-hisparse.py` — launcher/supervisor: systemd unit,
  fail-closed pins, engine env, warmup, startup audits
- `scripts/` — `serve-c2o-hisparse.sh` / `stop-c2o-hisparse.sh` /
  `bench-c2o-hisparse.sh` (gated, fail-closed)
- `references/accuracy-ref-c32x524288-c2o-hisparse-mtp2-20261223.jsonl` —
  the golden token gate for THIS engine (16 x 256 tokens, 2-pass
  determinism-verified; future boots of this engine must replay 16/16
  against it)
- `SHA256SUMS` — pins for every file in this directory

## Boot contract

- Hardware: 8x gfx90a GCD (MI250X class), > 1.8 TiB RAM available
  (the engine pins a ~1.7 TiB paired-NUMA host pool)
- `C2O_HISPARSE_ARCHIVE` must point at a **self-contained stack root**:
  `model/` (the sha-verified weights), `venv/` (vLLM 0.33 C2O fork venv),
  `home/`, `runtime/`, `apc-reference/`, `campaign/<ref>/` (the engine
  source checkout + native binary the launcher pins)
- sudo NOPASSWD for `systemctl`, `sync`, `drop_caches`
- Boot ~17 min: 13 allocation rounds -> POOLS=104 -> warmup -> startup
  audits -> native OpenAI API

## Commands

```
C2O_HISPARSE_ARCHIVE=/path/to/stack bash scripts/serve-c2o-hisparse.sh
bash scripts/stop-c2o-hisparse.sh
C2O_HISPARSE_BENCH=/path/to/bench-v2.1.sh bash scripts/bench-c2o-hisparse.sh
```

## Engine facts (measured)

- MTP:2 native (13 host pools/rank = 12 QSA layers + 1 MTP draft layer;
  `Stage7WorkerExtension` in all 8 workers)
- `enforce_eager` (the qualified regime)
- Deterministic at temp 0 (2-pass identical token streams)
- Bench anchors (2026-12-23, bench-v2.1): C1 decode 11.3-13.4 t/s flat
  1K-255K; C2 aggregate 19.1-23.1 t/s; C32 aggregate 88.7-101.6 t/s at
  1K-128K (APC auto per harness)

## Provenance

Qualified in the C32 x 524,288 campaign (2026-12-18):
`C32_SERVE_STARTUP=PASS RANKS=8 POOLS=104 CONTEXT=524288 MAX_SEQS=32` +
`C32_SERVE_HTTP=PASS`. Campaign receipt: `source/STAGE121_FINALIZE_PASS.json`.
This directory is a scrubbed, env-parameterized twin of the lab's c2o_hisparse
product; the lab keeps its own pinned copy. No lab paths, hostnames, or
user-specific data are in this tree.
