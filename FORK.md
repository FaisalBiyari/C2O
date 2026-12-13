# C2O — CDNA 2 Optimized vLLM

> **Experimental upstream integration candidate — not qualified for deployment.**
> This branch uses upstream main `cd6fd0b56734ff613cbba68317ad663b8c0e6b64`
> plus a reviewed source port of the historical C2O delta. The performance
> results, original tag baseline, and build notes below describe the historical
> v0.33.0 line, not the new candidate. See [C2O_INTEGRATION.md](C2O_INTEGRATION.md)
> for scope, known risks, changed runtime guards, and required tests. The
> integration candidate replaces the historical persistent GEMM caches with
> invocation-owned allocator-managed storage; CPU wrapper checks pass, but
> GPU graph replay, numerical correctness and performance remain unqualified.
> The candidate also adds actual-device and alignment guards plus a
> per-builder split-KV scratch budget (`C2O_ATTN_SCRATCH_MAX_MIB`, default
> 128 MiB; the stock baseline is never reduced). Explicit tile overrides
> must divide the KV-cache block size. The pinned reference stack is Python
> 3.14 / PyTorch 2.14.0+rocm10.1.0 / ROCm 10.1.0; do not reuse the historical
> binary environment or TunableOp cache as qualified artifacts. The candidate
> now also changes native skinny-GEMM device selection, direct launch
> contracts and persistent tail scheduling, so even a wheel
> built from the unmodified pinned upstream commit is insufficient. Build the
> exact candidate native sources and verify artifact provenance. Before
> native testing, approve the native manifest as described in
> [C2O_SUPPLY_CHAIN.md](C2O_SUPPLY_CHAIN.md#14-approved-native-artifact-identity--2026-12-13),
> set C2O_NATIVE_MANIFEST and C2O_NATIVE_MANIFEST_SHA256, then run
> `python tools/c2o_runtime_preflight.py --devices 8`. The gate checks
> approved bytes, not an independent source-to-binary attestation.

Fork of [`vllm-project/vllm`](https://github.com/vllm-project/vllm) carrying a small,
measured set of optimizations for **CDNA2 / gfx90a (MI250X GCD)**.

- **Base:** upstream tag [`v0.33.0`](https://github.com/vllm-project/vllm/tree/v0.33.0) — commit `4ba787ec9959e566d3b587a796dff07673324da5`
- **Historical v0.33.0 footprint in `vllm/`:** 9 files, +563 lines, −1 line.
  The historical delta had no C++/`csrc` changes or new dependencies; this is
  not the footprint of the newer integration candidate. Supporting files
  (`FORK.md`, `README.md`, `.gitignore`, `examples/`, `tunableop/`) are additive.
- **Compare with upstream:** `https://github.com/vllm-project/vllm/compare/v0.33.0...FaisalBiyari:C2O:c2o`
  (full upstream ancestry is retained — `git log` reaches the real vLLM history, so blame
  and `git bisect` work across the base)
- **License:** Apache-2.0 (unchanged from upstream)

## Repository layout (important)

This repository is a **GitHub network fork** of `vllm-project/vllm`, kept attached to
upstream so the **"Sync fork"** feature works.

| Branch | Content |
|---|---|
| `c2o` **(default)** | The C2O line: upstream `v0.33.0` (`4ba787e`) + C2O commits |
| `main` | Verbatim copy of upstream `main` — reserved for 1-click **Sync fork** |
| `dev/v0.0.3-decode-kernel` | Abandoned custom decode kernel (dead end, preserved) |

Two supporting directories carry what a plain clone needs to reproduce the lab result:
`examples/` (candidate qualification launch scripts, preserving both historical
TP8 profiles) and `tunableop/` (historical hipBLASLt algorithm cache, not loaded
by the candidate launchers — see its README for the hardware lock).

`main` intentionally carries **no C2O changes**: it exists so upstream can be synced into
the fork without touching the C2O line. The historical base is the `v0.33.0` **release tag**
(`4ba787e`), not an ancestor of current upstream `main`. The release line and upstream main
have a common ancestor (`4135590ffe0119dab806d78a7eee6dff3be2618e`) but diverged; 12
release-line commits are not in main's ancestry. This distinction is important for porting.

As of 2026-12-13, the C2O delta before this documentation correction comprised 19 commits
across 17 files relative to `v0.33.0`. To upgrade, sync `main`, then start an integration
branch from the existing C2O head and explicitly replay only the C2O delta onto the
pinned upstream head (for example, `git rebase --onto origin/main 4ba787e` on the local
integration branch, not on the protected `c2o` ref). Alternatively, construct a reviewed
merge that preserves both histories and ports the C2O delta to the upstream tree. Do not
blindly replay the release-only commits or force-push the stable branch. Resolve source
and API conflicts, check native ABI compatibility, and qualify correctness and performance
before promoting any candidate. Updating `main` alone does not update `c2o`.

> **Why the base is v0.33.0.** The lab ran the `vllm-0.33.0+rocm100` wheel. Its Python
> source was verified **byte-identical to upstream tag `v0.33.0` across all 3038 compared
> `.py` files**, so the C2O delta re-bases onto upstream cleanly, with no ROCm-patch noise.

---

## What it changes

Two mechanisms. Both are **source-level and env-gated**, so an untouched install behaves
like stock vLLM.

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

> ⚠️ **There is no runtime architecture check.** "gfx90a" appears in docstrings and in the
> measured dispatch table, but nothing inspects `gcnArchName`. The levers are opt-in
> precisely because they are *tuned for* MI250X, not *guarded against* other hardware:
> `c2o_smm`/`c2o_skinny_gemm` also accumulate internally in fp32 and store **bf16**
> regardless of input dtype. Enabling them on an unmeasured architecture is unvalidated —
> prefer a numerical spot-check (`temperature=0` output compare) before trusting throughput.

---

## Environment variables

**Only `C2O_ATTN_SEGMENTS` is on by default.** Everything else defaults to stock vLLM
behaviour or `0`.

| Variable | Default | Effect |
|---|---|---|
| `C2O_ATTN_SEGMENTS` | `256` | Parallel softmax segments for decode split-KV (stock = 16) |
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
| `C2O_EAGER_LCTX_TOKENS` | `0` | Drop below a token threshold out of the CUDA-graph path |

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

## Results (8× MI250X GCD, TP8, bf16)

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

## Build & run — integration candidate

The historical v0.33.0 build and Python overlay instructions remain in the
historical branch and release tags. **Do not use those binaries for this
candidate.** Follow [C2O_SUPPLY_CHAIN.md](C2O_SUPPLY_CHAIN.md) and the pinned
upstream ROCm documentation to acquire and validate the reference dependency
closure and native build. Python 3.14, ROCm 10.1.0, PyTorch
2.14.0+rocm10.1.0, and the exact Triton build are the reference targets.
No production-ready installer or qualified wheel is supplied on this branch.
The native C++ host corrections require a clean rebuild of the exact
candidate, not `VLLM_USE_PRECOMPILED` with unmodified upstream artifacts
or a Python-only overlay. Verify the candidate artifact hashes and native
build provenance separately from the runtime preflight.

After the matched native environment and local model are prepared:

```bash
python tools/c2o_runtime_preflight.py --devices 8
export MODEL=/path/to/local/model
./examples/serve-tp8-mtp2.sh --check
./examples/serve-tp8-nomtp-c3.sh --check
```

The wrappers preserve the historical TP8 MTP2/C1 and no-MTP/C3 model geometry.
They launch in the foreground, default to 16 split-KV segments with custom
GEMM tuning disabled, require the native gate before serving, accept only
loopback listeners and local model directories, and no longer load the
historical TunableOp cache. Set C2O_EXPERIMENTAL_TUNING=1 explicitly for
experimental hardware qualification; do not confuse it with a qualified
production profile. Stop with the terminal or service manager. The --check
option only validates launcher policy. See the supply-chain document for
remaining limitations and secure remote access considerations.
