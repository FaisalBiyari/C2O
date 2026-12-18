# C2O — CDNA 2 Optimized vLLM

Fork of [`vllm-project/vllm`](https://github.com/vllm-project/vllm) carrying a small,
measured set of optimizations for **CDNA2 / gfx90a (MI250X GCD)**.

- **Integration candidate:** upstream main commit
  [`8b82db49`](https://github.com/vllm-project/vllm/commit/8b82db49e2bddc884ccad9dafb15a45976b705a4)
  pinned on 2026-12-18 (Riyadh time). **Not hardware-qualified.**
- **Historical base:** upstream tag [`v0.33.0`](https://github.com/vllm-project/vllm/tree/v0.33.0)
  (`4ba787ec9959e566d3b587a796dff07673324da5`).
- **History preserved:** previous C2O head `4e8b03542f80c4bf5ee86a91e5a4e7515cbd98f1`
  and upstream commit are merge parents. The exact 20-commit C2O delta was identified
  against the release tag, not against the divergent main merge-base.
- **Footprint:** C2O-specific changes remain Python, documentation, examples, and
  the existing TunableOp cache; upstream itself changes native libraries and dependencies.
- **License:** Apache-2.0 (unchanged from upstream)

## Repository layout (important)

This repository is a **GitHub network fork** of `vllm-project/vllm`, kept attached to
upstream so the **"Sync fork"** feature works.

| Branch | Content |
|---|---|
| `c2o` **(default)** | The C2O line: upstream `v0.33.0` (`4ba787e`) + C2O commits |
| `main` | Verbatim upstream mirror — reserved for sync |
| `integration/upstream-2026-12-18-8b82db49` | Pinned upstream + reconciled C2O delta — candidate only |
| `dev/v0.0.3-decode-kernel` | Abandoned custom decode kernel (dead end, preserved) |

Two supporting directories carry what a plain clone needs to reproduce the lab result:
`examples/` (ready launch scripts, both production profiles) and `tunableop/`
(the pre-tuned hipBLASLt algorithm cache — see its README for the hardware lock).

`main` intentionally carries **no C2O changes**: it exists so upstream can be synced into
the fork without touching the C2O line. The historical base is the `v0.33.0` **release tag**
(`4ba787e`), not an ancestor of current upstream `main`. The release line and upstream main
have a common ancestor (`4135590ffe0119dab806d78a7eee6dff3be2618e`) but diverged; 12
release-line commits are not in main's ancestry. This distinction is important for porting.

The historical delta is 20 commits across 17 files relative to `v0.33.0`.
This candidate ports that delta onto the pinned main tree and retains both
histories; the 12 release-only commits remain in history, not blindly replayed
into the new source. The production branch and historical tags are not replaced.

### Integration changes and promotion gate

- All five GEMM modules, measured dispatch tables, both launch profiles and the
  original TunableOp CSV are retained. GEMM hooks now engage on gfx90a GPU tensors
  only, respect bias/dtype eligibility, and preserve upstream's L3 weight guard
  on fallbacks. Enabled C2O choices are evaluated before that guard on gfx90a.
- Split-KV remains 256 by default on gfx90a; other devices keep upstream's
  default/adaptive scratch sizing. An explicit power-of-two segment override
  disables the conflicting adaptive 16/64 reshape. Both prefill and decode knobs
  remain available; upstream batch-invariant launches are not overridden.
- The deleted legacy GPU runner's long-context policy is ported to Model Runner V2's
  `dispatch_cg_and_sync_dp(need_eager=...)`, using scheduled host-state indices.
  The threshold is off by default and dummy/capture batches are left alone.
- The examples use the current serve CLI and Python frontend. Upstream removed
  `--mamba-cache-mode align`; prefix caching remains enabled and hybrid Mamba
  block alignment is now handled by current upstream configuration.
- **ABI:** use a source build or precompiled native artifacts matching the pinned
  upstream commit, torch, ROCm and gfx90a. Do not overlay this candidate on the
  v0.33.0 wheel. The previously tuned CSV is historical and must be revalidated
  or regenerated for the new stack.
- **Required on the target 8xMI250X host before promotion:** native gfx90a build and imports;
  numerical GEMM/attention comparisons with C2O off/on; TP8 BF16 MTP=0 and
  MTP=2 generation and graph capture/replay; long-context thresholds;
  prefix-cache correctness and 1K/64K/128K/240K throughput/TTFT/ITL A/B against
  the historical release. Check the complete launch help and actual engagement
  logs. No GPU evaluation or native build was available for this source port.

Do not interpret historical measurements below as results on the candidate.

---

## What it changes

The source-level mechanisms are unchanged in intent. On gfx90a, segment tuning is on by default; other C2O optimizations are env-gated.

### 1. Decode attention — split-KV segment tuning

Long-context decode on MI250X is **HBM-bandwidth bound**, not compute bound. The stock
Triton flash-decode path split-KV'd into 16 parallel softmax segments, which left HBM
read bandwidth unsaturated at long context. Raising the segment count saturates it.

- `v1/attention/backends/triton_attn.py` — `NUM_PAR_SOFTMAX_SEGMENTS` 16 → **256** (env-tunable)
- `v1/attention/ops/triton_unified_attention.py` — env overrides for decode **and**
  prefill tile / warps / stages / BLOCKM, decode-only vs prefill-only scoped so one knob
  can never silently regress the other phase

This is the single largest win in the fork.

### 2. Small-M GEMM fast paths

At `M = 1..5` (single-token decode, and MTP `K=2` verify at 2..5 tokens) `rocBLASLt`
picks a poor `wvSplitK` kernel — a row-count cliff. Four modules hook the top of
`rocm_unquantized_gemm_impl`:

| Module | What it does |
|---|---|
| `c2o_gemv.py` | Triton M=1 GEMV fast path |
| `c2o_pad_gemm.py` | Pads the row count past the cliff (n3→4, n5→6) via a persistent no-zero-fill buffer |
| `c2o_skinny_gemm.py` | Native-M (2..5) Triton skinny GEMM for the winning TP-shard shapes |
| `c2o_smallm_dispatch.py` + `c2o_smm.py` | Measured `(N,K) → {M: backend}` dispatch table (pad / wvK / mm / tri), taking priority over the above |

Axis names differ between upstream's block and the C2O modules. In the table below
**tokens** = rows of `x` (upstream calls this `n`, the modules call it `m`), **out** =
`weight.shape[0]`, **hidden** = `x.shape[1]`.

| Path | Tokens accepted | Extra conditions |
|---|---|---|
| `C2O_GEMV` | `1` | bf16, contiguous, `out`/`hidden` divisible by the tile/block config |
| `C2O_PAD_GEMM` | `3` or `5` (padded to `4` / `6`) | bf16 or fp16, contiguous, upstream `weight_ok_for_wvsplitk` |
| `C2O_SKINNY_GEMM` | `2..8` | bf16, contiguous |
| `C2O_SMALLM_DISPATCH` | `1..5` (the upstream `wvSplitK` window) | `(out, hidden)` present in the measured table; selects pad / wvK / mm / tri |

Every path returns `None` when ineligible, so the caller falls through to stock
`rocBLAS`/`wvSplitK` unchanged. Engagement counters log each decision so you can **prove** a fast path is live rather than
assuming it.

> **Historical release:** there was no runtime architecture check. "gfx90a" appears in docstrings and in the
> measured dispatch table, but nothing inspects `gcnArchName`. The levers are opt-in
> precisely because they are *tuned for* MI250X, not *guarded against* other hardware:
> `c2o_smm`/`c2o_skinny_gemm` also accumulate internally in fp32 and store **bf16**
> regardless of input dtype. Enabling them on an unmeasured architecture is unvalidated —
> prefer a numerical spot-check (`temperature=0` output compare) before trusting throughput.
> The integration candidate adds a gfx90a GPU dispatch guard and bias/dtype checks.

---

## Environment variables

**Only `C2O_ATTN_SEGMENTS` is on by default.** Everything else defaults to stock vLLM
behaviour or `0`.

| Variable | Default | Effect |
|---|---|---|
| `C2O_ATTN_SEGMENTS` | `256` on gfx90a, upstream on other devices | Parallel softmax segments for decode split-KV (stock = 16) |
| `C2O_ATTN_TILE` | unset | Decode tile size override (decode only: `max_seqlen_q ≤ 1`) |
| `C2O_ATTN_WARPS` | unset | Decode launch warps |
| `C2O_ATTN_STAGES` | unset | Decode launch stages |
| `C2O_PREFILL_BLOCKM` | unset | Prefill BLOCKM (prefill only: `max_seqlen_q > 1`) |
| `C2O_PREFILL_TILE` | unset | Prefill tile size |
| `C2O_PREFILL_WARPS` | unset | Prefill warps |
| `C2O_PREFILL_STAGES` | unset | Prefill stages |
| `C2O_GEMV` | `0` | M=1 Triton GEMV fast path |
| `C2O_PAD_GEMM` | `0` | wvSplitK row-cliff bypass |
| `C2O_SKINNY_GEMM` | `0` | Native-M skinny Triton GEMM |
| `C2O_SMALLM_DISPATCH` | `0` | Measured per-(shape,M) dispatch table |
| `C2O_FORCE_MM` | `0` | Hybrid: M≥2 → TunableOp-tuned hipBLASLt, M=1 → v0.0.8 path |
| `C2O_SMALLM_VERBOSE` | `0` | Log dispatch decisions per (N,K,M) once |
| `C2O_SHAPE_CENSUS` | unset | Write a GEMM shape census to this path |
| `C2O_EAGER_LCTX_TOKENS` | `0` | Force non-graph dispatch when the conservative batch context bound exceeds this threshold |

Full lab production profile (matches both v0.11.0 launchers):

```bash
export C2O_ATTN_SEGMENTS=256
export C2O_PREFILL_BLOCKM=128
export C2O_PAD_GEMM=1
export C2O_SKINNY_GEMM=1
export C2O_SMALLM_DISPATCH=1
export C2O_FORCE_MM=1        # TunableOp hybrid: M=1 -> wvSplitK, M>=2 -> tuned hipBLASLt
export C2O_SMALLM_VERBOSE=1  # one-line dispatch decision log per (N,K,M); drop for quiet runs
```

> `C2O_ATTN_SEGMENTS=256` is already the compiled-in default, so it is listed for
> explicitness, not necessity. The other five are required to reproduce the measured
> numbers — **without them the GEMM levers stay off and you are effectively running
> v0.0.2 decode behaviour.**
>
> The one thing not expressible as a source default is the transport choice:
> `NCCL_PROTO=Simple` (prefill/concurrency) vs `NCCL_PROTO=LL` (MTP:2 decode) is a launcher
> environment variable. Both profiles are wired up in `examples/`, and the `TunableOp`
> algorithm cache that `C2O_FORCE_MM` depends on ships in `tunableop/`.

---

## Historical results (8× MI250X GCD, TP8, bf16; v0.33.0 base)

| Stage | Measurement |
|---|---|
| Stock vLLM 0.33.0, 240K decode | 25.64 tok/s |
| + segments 16 → 64 (v0.0.1) | 50.46 tok/s |
| + segments → 256 (v0.0.2) | 60.81 tok/s |
| Prefill 240K, `BLOCKM=128` (v0.0.3) | 2.44× vs stock |
| v0.11.0, MTP:2, C1 | 162.28 tok/s @1K · 88.83 tok/s @240K |
| v0.11.0, no-MTP, C3 | 192.96 tok/s agg @1K · 113.11 @240K |

**Ceiling reached.** 240K decode is pinned at ~60.6 t/s by HBM bandwidth. The v0.0.4
campaign established that no attention kernel can beat it on this hardware — the custom
HIP attention kernel measured **1.77–1.84× slower** than stock and lives on the
`dev/v0.0.3-decode-kernel` branch as a documented dead end.

---

## Version history

| Tag | Commit | Change |
|---|---|---|
| `c2o-v0.0.1` | `619ee70` | env plumbing + split-KV segments 16 → 64 |
| `c2o-v0.0.2` | `ec22842` | segments → 256 |
| `c2o-v0.0.3` | `f478aac` | env-gated M=1 GEMV + env-tunable 2D prefill config |
| `c2o-v0.0.8` | `4ec73d9` | GEMM fast path: row-pad bypass + skinny GEMM |
| `c2o-v0.0.9` | `653757c` | per-(shape,M) small-M dispatch + Triton small-M kernel |
| `c2o-v0.10.0` | `653757c` | code-identical to v0.0.9 (release cut) |
| `c2o-v0.11.0` | `7e6adc1` | code-identical to v0.10.0 — differs only at deployment level |

Tags are namespaced `c2o-*` because upstream vLLM already owns `v0.10.0` / `v0.11.0`.
The base import commit is upstream `v0.33.0` (`4ba787e`); the first C2O commit is
`3483fd9` (v0.0.1a env plumbing).

Branch `dev/v0.0.3-decode-kernel` (`227309d`) preserves the abandoned custom decode kernel.

> `v0.11.0`'s actual behavioural change is **per-profile NCCL protocol selection**
> (Simple for prefill, LL for MTP decode) plus extra hipBLASLt `TunableOp` cache entries.
> The protocol now lives in `examples/`; the cache lives in `tunableop/`. Neither is a vLLM
> source change, which is why they are not commits in the version table above.

---

## Relationship to C2E

[C2E](https://github.com/FaisalBiyari/C2E) delivers the **same optimisations as a vLLM
plugin wheel** (`vllm.general_plugins` entry point) instead of a fork — no vLLM source
edits, and it tracks newer vLLM (0.34.0).

- **C2E** → how these optimisations are *shipped*.
- **C2O** → how they were *developed*, and the forked-source form of record.

The fork's `v0.0.8` / `v0.0.9` commits cross-reference their C2E wheel equivalents.

`tunableop/tunableop-cache-gfx90a.csv` is also bundled in the C2E wheel. **Use one source of
truth** — if both are on the glob pattern, both files are merged and entry order decides
which value wins per key.

---

## Build & run

For this **candidate**, follow the pinned upstream [ROCm build instructions](docs/getting_started/installation/gpu.rocm.inc.md)
and target `gfx90a`. Use a separate environment and do not replace the existing
production venv. Install or build matching native artifacts before running examples.
The C2O delta is pure Python, but the upstream changes are not.

The historical `c2o-v0.11.0` tag can still be checked out and run in the original
validated ROCm environment.

### Reproducing the lab configuration

Two ready launchers, derived from the ones the lab actually runs (local paths removed,
flags and ordering preserved):

```bash
export MODEL=/path/to/your/model
./examples/serve-tp8-mtp2.sh        # TP8 + MTP:2, NCCL_PROTO=LL, max-num-seqs 1
./examples/serve-tp8-nomtp-c3.sh    # TP8 + no MTP, NCCL_PROTO=Simple, max-num-seqs 3
```

Each starts with a **purity gate** that asserts `import vllm` really resolves to this
checkout and that the C2O modules import — it fails loudly instead of silently serving
stock vLLM. `tunableop/README.md` explains the algorithm cache, its hardware fingerprint
lock, and how to generate your own for a different GPU or ROCm version.

The lab historically used a PYTHONPATH overlay on the matching v0.33.0 wheel.
That arrangement is **not** safe with this newer upstream tree unless every native
artifact is from the exact pinned source/compatible dependency stack.

The examples retain the historical TunableOp defaults; use
`PYTORCH_TUNABLEOP_FILENAME` for a newly validated cache, or set
`PYTORCH_TUNABLEOP_ENABLED=0` for untuned qualification runs.
