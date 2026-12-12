# TunableOp algorithm cache

> Historical v0.33.0 evidence only. The integration candidate disables this
> cache and force-MM in its qualification launchers. The new PyTorch/ROCm
> reference stack requires separate cache regeneration and correctness and
> performance qualification. The instructions below describe historical use,
> not approval to enable the cache on the integration branch.

`C2O_FORCE_MM=1` routes the `M ≥ 2` GEMMs to hipBLASLt through PyTorch's
**TunableOp**. To be a fast path rather than a slow one, it needs a *pre-tuned*
algorithm cache — without one, hipBLASLt falls back to its default heuristic and
the hybrid is roughly neutral. This directory carries the cache the lab measured with.

## File

`tunableop-cache-gfx90a0.csv` — 64 lines: 5 `Validator` rows + 59 tuned GEMM keys.

The `.csv` extension is the honest one. Upstream TunableOp examples often use
`...json`; **the content is comma-separated, not JSON.**

```
Validator,PT_VERSION,2.13.0
Validator,HIP_VERSION,715
Validator,HIPBLASLT_VERSION,100401-8d1ae90e
Validator,GCN_ARCH_NAME,gfx90a:sramecc+:xnack-
Validator,ROCBLAS_VERSION,5.6.0.8d1ae90e
GemmTunableOp_BFloat16_TN,tn_<M>_<N>_<K>_ld_<ldo>_<lda>_<ldb>,Gemm_Rocblas_<algoId>,<µs>
```

## ⚠️ The cache is fingerprint-locked

Those `Validator` rows are checked at load time. If your stack does not match
(torch / HIP / hipBLASLt / ROCm version, or GPU architecture), the entries are
**ignored silently** — you get correct results, just untuned, and the only visible
symptom is that `C2O_FORCE_MM` stops helping.

Verified target: **gfx90a (MI250X/MI250), torch 2.13.0, HIP 715, hipBLASLt
100401, ROCm 5.6-era rocBLAS.** On anything else — including gfx942 or a newer
ROCm — re-tune as below rather than trusting these numbers.

## Filename is a glob pattern, not a path

Torch rewrites `NAME.EXT` into `NAME?.EXT` and `glob()`s it, then **merges every
matching file** (`torch/cuda/tunable.py`). So:

| You set | Torch expands to | Matches |
|---|---|---|
| `.../cache-gfx90a.csv` | `.../cache-gfx90a?.csv` | `cache-gfx90a0.csv`, `…a1.csv`, … |
| `.../cache%d.json` | `.../cache?.json` | `cache0.json`, … |
| unset | `tunableop_results?.csv` | that pattern, in the cwd |

The `?` must consume **exactly one character**. That has two consequences people get
wrong:

- ❌ `FILENAME=cache-gfx90a0.csv` expands to `cache-gfx90a0?.csv` and matches **nothing** —
  including the file it is named after. TunableOp loads zero algorithms and says nothing;
  the only symptom is `C2O_FORCE_MM` quietly failing to help.
- ❌ `FILENAME=cache-gfx90a-.csv` looking for `cache-gfx90a-0.csv` also matches nothing,
  because the `?` lands *after* the hyphen.

✅ **Correct pairing here:** the file is `tunableop-cache-gfx90a0.csv` and the launcher sets
`FILENAME=…/tunableop-cache-gfx90a.csv` (no digit). The stem is deliberately one character
short of the filename. This mirrors the lab convention, where `tunable_cache.json` matches
`tunable_cache0.json … tunable_cache7.json`.

This is why a launcher pointing at a file that does not literally exist is *not* a bug —
and why a launcher pointing at a file that **does** exist may silently be one.

The shipped file is a single cache for all ranks: it is a **strict superset**, verified to
contain every row present in the lab's per-rank files and every row the C2E wheel ships.
To add real per-rank caches later, drop in `…a1.csv`, `…a2.csv`, … and they merge
automatically.

## Consuming it

```bash
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=0            # 0 = consume, do not re-tune
export PYTORCH_TUNABLEOP_FILENAME="$PWD/tunableop/tunableop-cache-gfx90a.csv"  # no digit: see above
```

## Generating your own (different GPU or ROCm)

```bash
export PYTORCH_TUNABLEOP_ENABLED=1
export PYTORCH_TUNABLEOP_TUNING=1            # benchmark alternatives at runtime
export PYTORCH_TUNABLEOP_TOPN=4              # candidates per op
export PYTORCH_TUNABLEOP_EXPORT=1            # write results on exit
export PYTORCH_TUNABLEOP_FILENAME="$PWD/my-cache.csv"
# run enough traffic to touch every shape you care about, then shut down cleanly
```

Two traps that cost the lab real time:

1. **Tune standalone, not inside a live server.** In-server tuning places the first
   (untuned) calls inside CUDA-graph capture, which pinned the worst algorithms and
   measured ~25 % slower than the control.
2. **Flush needs a clean exit.** The results file is written at shutdown; `kill -9`
   loses the whole run.
3. **Verify the glob, not the intent.** After choosing a name, confirm it resolves:
   `python3 -c 'import glob;print(glob.glob("<FILENAME>".replace(".","?.")))'` — it must
   list your cache. Zero matches is a silent, performance-only failure.

## Relationship to the C2E plugin

The `C2E` wheel also bundles this cache and installs it automatically. If you use
C2E, you do **not** need this copy — pick one source of truth, because two files
matching the same glob pattern will both be merged, and ordering then decides which
entry wins per key.
