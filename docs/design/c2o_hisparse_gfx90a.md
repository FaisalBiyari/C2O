# C2O HiSparse on CDNA2 (gfx90a / MI250)

Status: **integration candidate, not hardware-qualified**. This change builds
on the C2O upstream integration merge `83a74a5b30de04effefa483df37ff7dbaa89052b`.
It does not replace or rewrite the previous C2O production branch.

## Scope

The target is the local Qwen3.8 Flash Next checkpoint
(`Qwen4ExpForConditionalGeneration`), BF16 weights, BF16 main and indexer
cache, 2048/4 QSA selection (2051 expanded columns including the open
causal group), 12 target indexed-attention layers, TP8 on eight gfx90a
GCDs, MTP0, and a 524288-token maximum context. The cold, independent
C32/512K campaign is a qualification target, not an achieved result of
this port. Start with C1 and short contexts.

The AMD QSA owner now advertises its sparse cache role, binds the upstream
HiSparse cache handle, writes current KV to the device view, submits host
mirror updates and resolves decode selections through the upstream native
HIP residency manager. The regular GPU-only QSA path and its fused writer
remain the default unless HiSparse is enabled. The fused main-KV writer
is disabled in HiSparse mode because it targets the ordinary cache, not
the handle's current device view. The trained QSA indexer and expanded
selection are unchanged.

The attention kernel accepts physical token-row addresses as well as the
existing request-relative indices; it masks negative and out-of-page
indices and handles interleaved physical block strides. Decode uses the
native hot-buffer/host-miss plan, and prefill uses the live device copy
when all histories fit in the device view. Otherwise it compacts selected
host rows, prefers authoritative current device rows, and gathers host
misses into a temporary BF16 slab. Compaction preserves query-column
order, repeated selections and the causal tail. Each prefill partition
belongs to one request, with at most 540672 allocated rows (rounded to
a multiple of the kernel page and 1024 rows). Unlike the legacy dynamic
scratch allocator, this port allocates a conservative bounded upper
capacity without a host read of the GPU union size. It copies only
selected host misses; this is not a claim of equivalent scratch footprint
or speed. The dummy memory profile charges the prefill slab and a
compaction allowance before sizing persistent device KV.

The 512K profile provides the target-only importable YaRN override. It
preserves interleaved MRoPE sections [11, 11, 10], partial factor 0.25,
theta 10000000, rotary dimension 64, factor 2 and original trained
position limit 262144. The model layer checks the actual resolved rotary
table shape for long context. No max-context environment bypass is used.
Speculation, graphs, quantized cache, non-gfx90a execution and unsupported
selection geometry are rejected for this AMD HiSparse path rather than
silently routed to an unqualified implementation.

## Reuse versus unported historical work

| Component | Integration status |
| --- | --- |
| H0/H1 model, QSA math, indexer | Modern AMD owner plus expanded-index physical attention path; verify full logits and operator parity. |
| H2 host residency and writes | Uses upstream ROCm native HIP resolver, per-rank pinned host cache, invalidation, write-back, host mirror and hot buffer. Verify visibility/reuse on gfx90a. |
| H3 allocator and ownership | Uses modern HiSparse host/device/hot cache groups, not the obsolete 400-token experimental allocator. Requalify physical layout and allocation pressure. |
| H4 NUMA and registration | Candidate launcher discovers GPU-to-NUMA mapping, checks available node RAM, cgroup capacity and memlock, and requests strict upstream worker binding. Exact legacy paired-node/segmented locality placement, global allocation rounds, physical NUMA receipts and failure rollback at 8-NUMA-node host scale remain to be ported/qualified. |
| H5 prefill | Bounded per-request selected union, host-miss gather and device-source preference. Conservative static scratch bound replaces legacy actual-union rounded allocation; performance/peak HBM comparison open. |
| H6 APC and recurrent checkpoints | Upstream host manager publishes only sealed host-synced pages and explicitly disables fine-grained hash lookup. Block-aligned prefix caching is upstream functionality, but the historical four-token partial-hit/shared Mamba checkpoint, concurrent COW and eviction campaign are not yet requalified or equivalently ported. Do not force its flag. |
| H7 long RoPE | Target-only 512K override and resolved-table check added; boundary logits validation open. |
| H8 PLE | Upstream pinned-host PLE with explicit Engram CPU offload in launcher; exact table locality and lookup checks open. |
| H9 MTP0 | Requires no speculative config; historical target-only pool geometry checked by launcher. Confirm no draft weights/pools at runtime. |
| H10 native API | Launcher uses upstream Python OpenAI API, local-only bind, real model profile, no worker-injection script. End-to-end qualification open. |
| Stage13 QSA-fast | Operator-only graph replay regression test added; disabled in model path. Neither legacy evidence nor this port qualifies whole-model graphs. |

The archived experimental source is not installed as a replacement for
current vLLM. The source contracts were recovered from the Stage13 source
archive (SHA-256
`40bbb6aa12a368a7ad3ebb58f1af062a009305710b073a792e617f8bf34d0865`)
and the MTP0 V4 script (SHA-256
`9b39d1d222347fed8f37ed9d8fa14a17e435017d75cb0c4b08b89e9a09e458ac`).
Private logs, model paths, generated kernels, and raw experimental archives
are intentionally not included.

## Memory and preflight

For TP8 with one local KV head, each BF16 K+V token row is 1024 bytes.
The independent C32 × 524288 target therefore has:

- 16,777,216 positions across requests;
- 1,536 GiB of raw main history across 12 layers and eight ranks;
- 1,560 GiB physical main host-pool planning target (including margin);
- 95.37 GiB historical PLE allowance, plus 128 GiB operating allowance,
  for 1,783.37 GiB minimum available RAM in the cold profile.

Upstream GQA host budgets count **unique** KV heads; duplicated KV heads
occupy real memory in each private rank pool. The profile computes the
logical `host_pool_gib` from the physical plan and checkpoint geometry.
The indexer offload tier, if enabled for APC, needs a separately measured
budget; do not add it to the cold profile blindly. The 4 GiB free HBM
post-wave floor remains a hardware acceptance gate. The preflight is
conservative and can reject a machine whose historical paired-node
placement could fit: do not bypass a failed node gate.

## Qualification

Use a source-built ROCm vLLM with gfx90a enabled and the matching PyTorch,
Triton and compiled `hisparse_*` operators. On the target machine, run:

```bash
uv run --no-sync pytest -q tests/models/qwen4_exp/test_qsa_hisparse_amd.py
uv run --no-sync pytest -q tests/models/qwen4_exp/test_qsa_amd.py
uv run --no-sync pytest -q tests/v1/core/test_prefix_caching.py tests/v1/core/test_kv_cache_planning.py
```

The new tests cover physical-address equivalence to logical paged QSA and
an independent FP32 oracle, padded physical strides, sentinel rows,
2051-column selections, row union compaction, live-device-versus-pinned-host
gather, YaRN geometry, and operator-only graph replay. They must run on
real hardware; a skipped GPU test is not a pass.

To check the profile without starting a service:

```bash
python examples/deployment/serve_c2o_hisparse.py --model /path/to/checkpoint
```

After the check and GPU tests pass, add `--launch` for a C1/8192 cold
smoke run. It purposely disables APC, makes MTP0/eager explicit, and
does not expose the service beyond loopback. Do not replace the working
service. Change `--port` if needed.

The eventual capacity preflight (still no launch):

```bash
python examples/deployment/serve_c2o_hisparse.py --model /path/to/checkpoint \
    --context 524288 --concurrency 32
```

Required progression: C1 cold/warm, forced-token logits versus the
frozen reference, 262143/262144/262145 and 524287 boundary tests, independent
C2/C4/C8/C16/C32 cold histories, cancellation and reuse, then controlled
shared-prefix APC/COW/eviction once H6 is ported. Measure each rank's
peak and post-wave HBM, physical NUMA placement, pinned bytes, free RAM,
actual host and device cache capacity, RAS/ECC, preemptions and request
latencies. Preserve raw results separately. Reject nonfinite logits,
unexpected misses/reuse, stale rows, OOM, process restarts or any rank
below the 4 GiB post-wave reserve. Do not claim a release, MTP2 parity,
or whole-model graph speedup until independent tests substantiate it.
