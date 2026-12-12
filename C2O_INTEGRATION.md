# C2O upstream integration candidate — 2026-12-13

**Status: source port only, NOT qualified for production or release.**

## Identity and merge policy

- Exact upstream main: `cd6fd0b56734ff613cbba68317ad663b8c0e6b64`.
- Previous C2O head: `4e8b03542f80c4bf5ee86a91e5a4e7515cbd98f1`.
- Historical release base: `4ba787ec9959e566d3b587a796dff07673324da5`.
- Common ancestor of the release branch and upstream main:
  `4135590ffe0119dab806d78a7eee6dff3be2618e`.
- The previous C2O head has 20 commits across 17 files relative to the release
  base, including the ancestry documentation fix.
- The merge candidate uses the upstream tree as its base, applies the C2O net
  delta, and records both parents. The twelve release-only upstream commits
  are not blindly replayed over newer main; their original history remains
  reachable via the first parent and historical tags.
- Neither the main mirror nor the stable c2o branch is rewritten. No tags,
  owner-only rules, permissions or Actions settings are changed.

## Source port

- Preserve the five C2O GEMM modules, two executable launchers, and TunableOp
  files byte-for-byte. Keep upstream README and gitignore changes plus the
  C2O banner/cache exception; preserve Dependabot version-update suppression.
- Move the default 256 split-KV segments to a CDNA2-only metadata-builder
  instance setting for unquantized KV, outside batch-invariant mode. Keep
  upstream's global 16-segment constant and its adaptive 64/16 scratch ratios.
  Values 16 through 1024 are accepted as powers of two; 256 is the historical
  default, and 16 allows a stock-segment comparison.
- Scope launch overrides to unquantized causal fp16/bf16 attention on gfx90a.
  Apply prefill overrides only when upstream actually selected 2D, and never
  to multi-query 3D verification. Decode tile overrides apply to single-query
  split-KV; warps/stages retain their single-query scope. Reject invalid tuning
  values rather than allowing zero block sizes or invalid launch dimensions.
- Preserve new upstream GEMM paths and eligibility checks. C2O GEMM fast paths
  now require gfx90a, same-device/same-dtype contiguous matrices, matching K,
  and no bias. The custom Triton small-M path additionally requires bf16.
  Bias-bearing, unsupported-layout, and other-architecture calls fall through
  to upstream. This intentionally narrows the old unguarded behavior.
- Port the optional long-context eager threshold to the new
  `vllm/v1/worker/gpu/model_runner.py` and its `need_eager` DP dispatch,
  using maximum per-request computed-plus-scheduled context and excluding dummy
  batches. The original runner file is absent upstream and is not resurrected.
- Add CPU-only configuration regression tests.

## Verified evidence — 2026-12-13

- GitHub verified the merge's two exact parents and a delta of 20 files
  against the pinned upstream head, with zero upstream commits missing.
- All nine retained kernel/launcher/TunableOp blobs match their historical
  Git blob IDs; the two launcher files retain executable mode.
- Independently reconstructed the exact committed configuration module and
  test file and verified both Git blob SHA-1 identities before executing
  `python -m pytest -q tests/test_c2o_config.py`: **9 passed**. This is a
  CPU-only configuration test, not a full upstream test run or native build.
- Both protected branch and tag rulesets remain active, with the exact
  owner as the sole bypass actor. All seven historical C2O tags are intact.
- GPU qualification, full-tree lint/build and integration regression tests
  have not been executed. This candidate is not promoted to `c2o`.

## Qualification gates (all pending unless separately evidenced)

1. Validate the exact upstream tree and all retained C2O blobs; run syntax,
   lint, CPU tests and upstream attention/GEMM/runner regression tests.
2. Review persistent pad and split-K workspace caches: current historical
   cache ownership is not proven across devices, concurrent streams or graph
   captures. In particular the split-K cache lacks a device/stream key. Do not
   enable these levers in production until ownership, replay, and concurrency
   are qualified or corrected. The source modules are retained for porting,
   not asserted to be safe.
3. Verify bias, dtype, noncontiguous layouts, mixed shapes, and architecture
   fallbacks; compare outputs and numerical tolerances against upstream.
4. Test new split-KV scratch sizing, 16/256 segment A/B, 2D prefill and 3D
   speculative verification, batch-invariant and quantized-KV fallback,
   long-context graph/eager selection and DP synchronization.
5. Build against the current upstream ROCm/PyTorch/Triton/native extension
   ABI. Do not reuse a v0.33.0 binary wheel with this newer source tree.
6. Validate the new server CLI and launcher flags, TunableOp fingerprint,
   collective/NCCL settings and both historical TP8 production profiles
   on MI250. Benchmarks in FORK.md are historical, not candidate results.
7. Audit inherited Actions workflows before enabling them and verify account
   credentials, collaborator/deploy-key controls and owner-only rules.
8. Promote only after qualification, by a normal fast-forward from c2o to
   the reviewed merge descendant. Do not publish new release tags yet.
