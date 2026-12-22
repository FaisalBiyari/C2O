# C2O on CDNA2 (gfx90a / MI250X) — build & deploy

vLLM **v0.35.0** + C2O kernels + **HiSparse** for CDNA2. Verified on 8× MI250X
(TP8), Qwen3.8-Flash-Next bf16, **C32 × 524,288 context per request**.

- Branch: `cdna2` · Tag: `c2o-cdna2-20261222`
- What is in this tree (all verified, all on):
  - C2O small-M GEMM dispatch + fused QK-norm+mrope+gate kernel (gfx90a Triton)
  - QSA single-row decode kernel profile for CDNA2 (bitwise-identical, 1.05–1.11×)
  - HiSparse ported to ROCm/gfx90a (per-rank private pinned host pools)
  - H4 paired-NUMA host-pool allocator (plan → mbind → touch → hipHostRegister,
    byte-exact audit, transactional rollback)
  - Strict-accuracy CUDA graphs (`mode=0` + `FULL_DECODE_ONLY`, 5.9× decode vs eager)

## Hardware / OS

- 8× MI250X (gfx90a), 64 GiB HBM2e each
- ≥ 1.9 TiB system RAM for C32×524K (measured floor: **1,783.37 GiB** available)
- Ubuntu 26.04 / kernel 7.0.x, `amdgpu` driver, `/dev/kfd`
- `/tmp` ≥ 20 GB free before any boot (JIT workspace)
- memlock unlimited — the launcher applies it when run as root

## Build

```bash
# 1. env: Python 3.14, ROCm 10.1 userspace SDK, vLLM deps
uv venv --seed --python 3.14 venv        # --seed: installs pip (bare uv venvs
                                          # have none; python -m ensurepip also works)
# AMD index: https://stable.repo.amd.com/rocm/whl-next/
# (requirements pins: torch 2.14.0+rocm10.1.0, amdsmi==27.2.0,
#  amd-quark==0.14, tilelang==0.1.15, apache-tvm-ffi==0.1.12 —
#  amdsmi is REQUIRED for vLLM 0.35 ROCm platform detection)
venv/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "rocm[libraries,devel,device-gfx90a]==10.1.0" \
    "torch[device-gfx90a]==2.14.0+rocm10.1.0" \
    "torchvision[device-gfx90a]==0.29.2+rocm10.1.0" \
    "triton==3.8.0+git669b31ac.rocm10.1.0" "pybind11==3.0.4"
venv/bin/python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    -r requirements/rocm.txt
venv/bin/python -m pip install cmake==3.31.10 ninja==1.13.2 setuptools wheel
venv/bin/rocm-sdk init                     # expands the _rocm_sdk_devel payload

# 2. build (30-60 min) — venv bin must be on PATH (setup.py finds cmake there)
export PATH=$PWD/venv/bin:$PATH
VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx90a MAX_JOBS=$(nproc) \
  CMAKE_ARGS="-DCMAKE_HIP_FLAGS=-D_GLIBCXX_ASSERTIONS" \
  venv/bin/python setup.py develop
```

- `-D_GLIBCXX_ASSERTIONS`: **required on GCC 16 hosts** (libstdc++-16 dev headers
  break device code with `__glibcxx_assert_fail`); harmless elsewhere.
- Verify: `import vllm` OK **and** the 4 HiSparse ops registered
  (`torch.ops` census in `tests/`) — import-only checks miss registration gates.

## Serve (C32 × 524,288, HiSparse)

`examples/deployment/serve-c32-524k-cdna2.sh` — env-parameterized, self-daemonizing,
fail-closed preflights, **port 8000 by default**.

Required before first boot:
1. **H4 plan dir** — the serve entrypoint generates a fresh production plan on
   EVERY boot (planner: `vllm/v1/hisparse/numa_plan.py`, homes derived from live
   GPU→NUMA topology; fail-closed on insufficient per-socket RAM) and writes it
   into `C2O_PLAN_DIR` — the dir just needs to exist/be creatable. Old plans
   accumulate there; archive or prune them, never the dir itself.
2. Env (verified regime — change only with a full re-verification):

```
NCCL_ALGO=Tree  NCCL_MIN_NCHANNELS=112
HSA_NO_SCRATCH_RECLAIM=1  HSA_ENABLE_SDMA=0  HSA_FORCE_STD_CONCURRENT=1
TORCH_BLAS_PREFER_HIPBLASLT=1
C2O_H4_ENABLE=1  C2O_SMALLM_DISPATCH=1  C2O_FORCE_MM=1
--compilation-config.mode=0
--compilation-config.cudagraph_mode=FULL_DECODE_ONLY
```

3. **Do not enable inductor/torch.compile fusion** (`mode=0` is the accuracy
   contract — fusion flips near-tie tokens on this hybrid model) and do not use
   `NCCL_ALGO=Tree` alternatives that change collective reduction order.

APC: `--enable-prefix-caching --prefix-cache-retention-interval 4032` (= 9×448,
the scheduler block for this layout) + `--enable-mamba-shared-prefix-checkpoint`.

## Verified numbers (8×MI250X TP8, QFN bf16, no quant, no MTP)

- **C32 × 524,288 capacity: established** — 1.69 TiB host-pinned KV,
  0 misplaced NUMA bytes, 0 cross-socket
- Decode C1: **51.6 t/s** @ 1K ctx · **47.9 t/s** @ 245K ctx
- Prefill: **6,100 t/s** @ 1K · **9,200 t/s** @ 245K (best-day; host state
  varies ~5% day to day)
- C32 aggregate decode: **~680 t/s** @ 1K
- Greedy token streams are deterministic per verified regime; freeze a reference
  per config and replay it (T-gate) after every change

## Known limitations (measured-closed, do not re-investigate)

- Custom / peer-read all-reduce: **locked out** on this XGMI topology
  (RCCL Tree is the verified path)
- aiter: no bf16 head-dim-256 kernels exist (N/A for this model)
- MoE tile tuning: no in-server gain (standalone `do_bench` wins do not transfer
  to graph-captured execution)
- BF16 only; MTP excluded by design
