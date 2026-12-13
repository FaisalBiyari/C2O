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

- At the initial merge, preserve the five C2O GEMM modules, two executable
  launchers, and TunableOp files byte-for-byte. The GEMM modules have since
  undergone the workspace and operand safety corrections described below.
  Keep upstream README and gitignore changes plus the C2O banner/cache
  exception; preserve Dependabot version-update suppression.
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
- At the initial merge all nine retained kernel/launcher/TunableOp blobs
  matched their historical Git blob IDs; the two launchers retained executable
  mode. Subsequent GEMM source changes are separately identified below.
- Independently reconstructed the exact committed configuration module and
  test file and verified both Git blob SHA-1 identities before executing
  `python -m pytest -q tests/test_c2o_config.py`: **9 passed**. This is a
  CPU-only configuration test, not a full upstream test run or native build.
- Both protected branch and tag rulesets remain active, with the exact
  owner as the sole bypass actor. All seven historical C2O tags are intact.
- GPU qualification, full-tree lint/build and integration regression tests
  have not been executed. This candidate is not promoted to `c2o`.

## Workspace ownership and graph capture — source correction

Source commit: `71757ff9c5bafc2aba7be1416ab1f78482609385`.
Regression-test commit: `142638fdb5985ee0f81ac2a1f104c88abffeb33e`.

- Remove the process-global row-padding and split-K GPU tensor caches.
  Invocation-local tensors use PyTorch's stream-aware allocator; graph captures
  use its graph-private pools. The pad tail is still not zero-filled because
  its rows are discarded. Native wvSplitK selects the operand device and its
  current CUDA/HIP stream in the pinned upstream C++ source.
- Split-K starts with an invocation-owned zeroed FP32 accumulator; zero
  initialization is part of the captured operations. Convert the result once
  to BF16 rather than allocate and copy a second BF16 output. Restrict each
  K tile to its assigned split interval, including non-divisible test cases.
- Share a device and operand guard across dispatch and the four fast-path
  entry points: ROCm, actual gfx90a device, matching current device, matching
  positive 2D shapes and K, contiguous storage, supported matching dtype,
  and signed-int32 element-offset bounds. The Triton GEMV, skinny and small-M
  paths require BF16; the pad path supports BF16/FP16, rejects bias, and
  retains the upstream shape constraints. The only new cached values are
  immutable device architecture metadata, not tensor storage.
- Shape census file writes are skipped during graph capture. The measured
  kernel tuning tables remain unchanged.

### Reproduced offline tests

The five changed GEMM module/helper files, the original configuration module
and test, and both new test files were reconstructed locally and checked
against their exact Git blob IDs. The five GEMM files passed Python syntax
compilation. Local Python 3.13.5 / PyTorch 2.10.0+cpu, no Triton or ROCm device:

```sh
python -m pytest -q --noconftest tests/test_c2o_config.py tests/c2o_cpu tests/c2o_gpu
# 37 passed, 9 skipped
```

Of the 37 CPU passes, 9 are the original configuration tests and 28 are new
host-wrapper cases: operand rejection, actual CPU fallback, mocked FP16/BF16
padding and split-K accumulation, fresh scratch allocation, and evaluating
the exact source split-mask expression against CPU tensors. No actual Triton
kernel was compiled or executed; mocked launches do not prove GPU numerical
correctness.

Nine hardware cases are collected but skipped in the CPU environment:
same-shape concurrent streams, independent graph capture/replay with changing
inputs, and multiple devices in one process, each for the 3-to-4 row pad,
5-to-6 row pad, and tuned 8-way split-K path. Execute on the matched upstream
ROCm/native build using `python -m pytest -q --noconftest tests/c2o_gpu`.
The multi-device cases require at least two gfx90a devices. The graph tests
intentionally use independent private pools, not concurrently replayed
graphs sharing a memory pool. Their preliminary numerical comparison uses
FP32 CPU reference accumulation with BF16 output and explicit 0.02 relative
and absolute tolerances; expand shape, precision and stress coverage before
release.

**Status:** source correction and targeted CPU checks complete. Native build,
GPU memory lifetime, graph replay, actual numerical agreement, multi-stream
concurrency, full integration tests, and MI250 throughput remain pending.
The safer per-call allocation model may affect eager overhead and graph
pool memory consumption; do not assume historical throughput is retained.

## Numerical configuration and native compatibility — 2026-12-13

Source/policy commit: `a922439268e5a3acb2b8b336ef4d480af7e0e86f`.
Native preflight commit: `a20cec175f2043593df8500497a1d4e264fee01c`.

- Attention metadata now checks the actual target device rather than relying on
  the process-global architecture flag. C2O segment tuning is limited to
  unquantized, non-batch-invariant gfx90a attention with a positive power-of-two
  query-head/KV-head ratio. The upstream global segment constant stays 16.
- `C2O_ATTN_SCRATCH_MAX_MIB` defaults to 128, accepts 1..4096, and limits the
  three FP32 split-KV buffers per metadata builder by halving the requested
  segment count down to a minimum of 16. Bytes = rows * query_heads *
  (padded_head_size + 2) * segments * 4. This is not a global GPU-memory
  limit: multiple builders can allocate independently and the stock baseline
  is not reduced even if it exceeds the budget. Memory and throughput still
  need to be measured on the target configuration.
- Prefill-only overrides are excluded from upstream multi-query 3D verification,
  large-head tuned paths and incompatible query groups. Explicit tile sizes
  must divide the KV-cache block size. Unsupported layouts keep upstream
  behavior; invalid explicit options on supported paths fail with a diagnostic.
  The stock tile defaults are not changed by this restriction.
- All C2O device checks now share a bounded cache of immutable device metadata.
  GEMM guards require 16-byte-aligned input and weight addresses, not merely
  contiguous tensors. The pinned native skinny kernel uses vector loads;
  offset views on the current gfx90a device with incompatible operand alignment
  route to generic linear instead of re-entering the native skinny path.
  This fallback also applies when C2O GEMM flags are disabled. Bias-bearing
  C2O calls remain excluded.
- The long-context eager hook checks the actual runner device.

Offline qualification: the five changed helper/test blobs and the two new
preflight/test blobs were matched against exact Git blob IDs after committing.
The prior GEMM modules and prior tests also matched their recorded blob IDs.
Local Python 3.13.5, PyTorch 2.10.0+cpu:

```sh
python -m pytest -q --noconftest tests/test_c2o_config.py tests/c2o_cpu tests/c2o_gpu
# 68 passed, 9 skipped
```

This adds 31 CPU cases since the workspace stage: scratch arithmetic, phase and
geometry validation, unaligned operand rejection, and preflight policy.
The larger edited attention and runner modules were reviewed at source level;
their complete import/build and runtime tests have not been executed.

### Pinned native reference

The exact upstream source's `docker/Dockerfile.rocm_base`, ROCm installation
documentation and CMake configuration specify:

| Component | Reference target |
|---|---|
| Python | 3.14 (reference ROCm image; project metadata allows 3.11–3.14) |
| ROCm TheRock SDK | 10.1.0 |
| PyTorch | 2.14.0+rocm10.1.0 |
| torchvision | 0.29.2+rocm10.1.0 |
| Triton | 3.8.0+git669b31ac.rocm10.1.0 |
| Triton branch | 669b31ac |
| AITER | v0.1.31.post1 (build targets gfx942/gfx950, not gfx90a) |
| Native build architecture | gfx90a (included in upstream supported list) |

The ROCm skinny GEMMs link into `_C_stable_libtorch` and register the
`_rocm_C::wvSplitK` schema and CUDA/HIP dispatch implementation. The stable
LibTorch C-shim target is PyTorch 2.11, but this is not a guarantee that all
extensions or the Python runtime work with the old 2.13 stack: CMake's ROCm
reference is PyTorch 2.14. Use a clean matched build, not a Python overlay on
v0.33.0 binaries. For ROCm the pinned source docs use `python3 setup.py develop`
and explicitly warn that `pip install .` is not the supported source path.
An unmodified upstream precompiled artifact is not sufficient for this
candidate's native source changes. Build the exact candidate and approve
its artifact identity and provenance before native execution.

The reference installation also lists a specific Triton-kernels source pin
(`3ef5021860f07f76820cce2e4c8e92d5e834bf39` in Dockerfile.rocm), which is distinct
from the Triton compiler wheel revision. Do not conflate them. The upstream
ROCm requirements pin tilelang 0.1.15 and apache-tvm-ffi 0.1.12; setuptools
constraints intersect at >=78.1.1,<80.0.0. The common requirements explicitly
defer the fix for GHSA-h35f-9h28-mq5c. Dependency closure acquisition, independent
vulnerability screening and any version remediation remain open; do not
unilaterally relax these constraints.

A read-only environment gate is available after independent native manifest
approval (see C2O_SUPPLY_CHAIN.md section 14):

```sh
python tools/c2o_runtime_preflight.py --devices 8 \
    --native-manifest /approved/native.json \
    --native-manifest-sha256 "$APPROVED_NATIVE_SHA256"
```

It requires the exact reference package metadata, approved native identity,
homogeneous visible gfx90a devices, source/native module origins within
this checkout, and the expected operator schema and registration. It does
not install anything or execute a kernel. In the available CPU environment it correctly returned exit 1, with
five package/Python mismatches. A positive native preflight result has not
been obtained; registration is not evidence of actual kernel execution,
binary provenance, code-object coverage or numerical equivalence.

### Required before promotion

- Acquire and verify the exact dependency closure and build artifacts; use a
  separate qualification environment with `PYTORCH_ROCM_ARCH=gfx90a`.
- Inspect native linkage and gfx90a code objects, run the preflight and native
  numerical tests, then the existing upstream
  `tests/v1/attention/test_triton_attn_metadata_builder.py` and
  `tests/v1/attention/test_triton_attn_segments.py` regression tests. Verify
  relevant fp16/bf16 GEMM, offset-view fallback, and runner graph/DP behavior.
- The historical TunableOp cache is fingerprint-locked to PyTorch 2.13/HIP
  715 and the recorded BLAS libraries. Do not use it as qualified tuning data
  on this stack. The candidate launchers now disable the historical cache,
  require local models and native preflight, and run in the foreground.
  Their actual CLI/worker and runtime behavior remains unqualified.
- Run full lint/build, end-to-end correctness and the TP8 MI250 throughput
  comparisons. Source-only fixes and CPU mocks do not close the GPU gate.

## Supply-chain and launcher hardening — 2026-12-13

- `82972ccc62d8a37fe6f33ff3da9ab73496965255`: candidate launch policy,
  foreground process ownership, explicit tuning opt-in, loopback-only
  listener, native preflight and eight local policy tests.
- `85b36893f118f22215fef7ff03958aaaa182ffa3`: offline manifest/hash/metadata
  verifier and 12 synthetic wheel tests.
- `aba6dc960f1ac63b4416d978ea52574f088234b4`: independent push-only
  standard-library regression workflow, remote run not observed.
- Local unittest discovery: 20 passed, no accelerator required. Exact blob
  identities matched before commits were applied. The prior 68 CPU tests
  and nine GPU skips are previous-stage evidence, not rerun here.

See [C2O_SUPPLY_CHAIN.md](C2O_SUPPLY_CHAIN.md) for exact source-input
identities, advisory scope, dependency acquisition/closure gates, launcher
instructions and Actions findings. Package acquisition was blocked by the
local runtime's unavailable DNS/network access. No lockfile, native ABI
qualification, comprehensive vulnerability scan or remote CI pass is claimed.

## Extended archive/closure qualification — 2026-12-13

Added strict wheel RECORD verification and target-specific dependency
closure validation. Executed 15 new synthetic archive tests and 17
synthetic metadata tests locally; matched committed code/test blobs to
the tested files. Reconstructed direct reference inputs, resolved 14
native source references and observed four published candidate wheel
hashes. Verified that TileLang 0.1.15's source constraint excludes FFI
>=0.1.13 and that patched setuptools research versions do not satisfy the
active ceilings. No actual archive was acquired or patched build tested.
See [C2O_SUPPLY_CHAIN.md](C2O_SUPPLY_CHAIN.md) section 7 and
[reference inputs](qualification/c2o_reference_inputs.json) for evidence,
limitations and remaining gates. Remote CI is still unverified.

## Native artifact, SBOM and reproducibility tooling — 2026-12-13

Added read-only ELF/AMDGPU header inspection, a CycloneDX 1.6 incomplete
Python-wheel SBOM generator and a byte-identity build-output comparison
tool. The three tools and their tests passed 27 newly executed offline
cases, including a real locally compiled host ELF. All six code/test blobs
matched their locally tested identities. These tools provide scoped
evidence only; no actual ROCm dependency wheels or binaries, complete SBOM,
independent native builds, signed provenance, or GPU ABI/performance
qualification were obtained. No kernel/tuning source was changed.
See [C2O_SUPPLY_CHAIN.md](C2O_SUPPLY_CHAIN.md) section 8 for commands,
limitations and next source-audit targets. Remote CI remains unverified.

## Device-specific native dispatch and eager override — 2026-12-13

- `cd9dc2534d776cdeb2fec09c3eb850ab54c33ea1`: use the operand GPU index
  rather than device 0 for the ROCm CU query. On gfx90a the Python
  dispatch now conservatively requires matching device/dtype, positive
  contiguous 2D operands, compatible K and alignment, signed-int32
  element-offset bounds, and ordinary compatible vector bias or no
  bias. Unsupported cases use generic linear; they must not silently
  re-enter the upstream native skinny route. Direct row padding checks
  the supplied CU count against the actual device before a native
  launch. The gfx950 reduction-counting and RDNA4 skinny paths are
  excluded for actual gfx90a operands. The C2O tuning tables are unchanged.
- `a3f625a8a08039c3cbcf9bc7902f82be9fbd3e9d`: the native skinny-GEMM
  host predicates no longer cache the first device's architecture or
  LDS size for the process. Resolve the guarded current device through
  upstream's existing per-device property cache, with string views;
  preserve the existing architecture/LDS predicates. Move SWMMAC's
  architecture check after its device guard. This is a native C++
  change and requires a fresh build of the candidate itself.
- `4455fa25103b7a380494636150d200d412340848`: validate the optional
  long-context eager threshold before accessing request metadata. The
  disabled path avoids the previous per-step NumPy indexing, widening
  and addition; exclude profiling explicitly. Enabled batches still use
  the strict greater-than threshold, int64 context sum and existing DP
  graph coordination.

Local targeted evidence: 24 new Python native-dispatch policy/isolated
dispatch cases, two native host predicate/order cases (including a
standalone g++ compilation with simulated current-device properties),
and 11 isolated runner-decision cases passed. The previous 27 native
artifact/SBOM/build-comparison tests were also rerun successfully,
using the exact six committed blobs. This is 37 new passes plus 27
rerun passes, not a fresh full-suite pass. The new helper and test blobs
matched the tested files. The dispatcher, predicate and runner excerpts
were checked against their tested source fingerprints before applying
the commits. Full module imports, HIP translation-unit builds and
actual native launches were not executed. The existing workspace tests
were adjusted to mock the new CU check, but their complete suite was
not rerun in this stage.

Conservative generic fallback can change backend selection for valid
non-2D, non-contiguous, or unusual-bias operands; requalify performance
and numerical behavior. The C++ property-cache change adds current-device
queries to native host dispatch. Its overhead is unmeasured. The direct
upstream native operator API is not comprehensively hardened by the
Python guard; direct callers and remaining native indexing/launch
validation require separate review. Mixed-architecture vLLM execution
as a whole is not certified. The source-only and mocked CPU evidence
does not qualify gfx90a GPU numerics, graph replay, DP agreement or
performance.

## Direct native operator contracts and persistent tail scheduling — 2026-12-13

- `f01bec3c9e114450469d8da33e959390e7b64699`: add the standalone
  `csrc/rocm/skinny_gemms_contract.h` geometry helpers and use them in
  direct wvSplitK and LLMM1 launchers. Validate CUDA/HIP device agreement,
  ranks before size access, compatible K, supported dtype, row strides,
  positive dimensions, aligned vectors, signed-int32 indexing/product
  bounds, positive grid dimensions and the selected device's grid/thread
  limits. wvSplitK accepts supported padded weight row strides and positive
  tuning grids within the validated bounds; the separate C2O padding
  helper still requires the actual CU count. Explicit bias tensors must
  match device/dtype and broadcast to the output with contiguous rank-one
  or rank-two layout. An empty bias tensor is no longer an implicit
  substitute for None in these direct calls.
- LLMM1 accepts only rows_per_block in {2,4,8,16}, complete output row
  groups and at most 16 reduction waves. Compute its full-wave block size
  from the guarded device's properties, not the prior host-global warp
  query. Retain the 8192-element K limit on wave64, with a 4096-element
  limit on wave32; the Python dispatch also avoids the old wider RDNA
  LLMM1 launch where its platform predicate identifies wave32. Idle lanes
  contribute zero without evaluating uninitialized multiply-add inputs.
  The existing arithmetic for active lanes is unchanged.
- `6a583ee7b25d11973e9dce5589ccced64566ed3`: remove the backwards
  adjustment of the persistent logical output tile index in the fragmented
  hf and hf_big variants. Keep the existing clamped weight loads and mask
  final stores by m+y<M. In the CPU schedule model, M=481, tile=2,
  16 active waves and grid=1 gives 16 versus 17 iterations in the old
  large-K loop; the corrected model gives 16 for every active wave.
  Representative enumeration checks exact once-only output coverage and
  equal active-wave loop counts. This is a scheduling model, not evidence
  that every GPU barrier, inactive-wave behavior or kernel memory access
  is qualified. No tuning table or tile-choice policy was changed.
- `6a444a4b6c0e814ec6231ac400b404cfc0784f93`: add 23 deferred direct
  gfx90a test cases covering FP16/BF16 numerical checks with exactly
  representable small operands, invalid inputs and launch geometries,
  idle lanes, full-wave reduction limit and the fragmented large-K
  single-workgroup case.

### Actual evidence and limitations

Four new offline unittest cases passed (one standalone C++17 compile/run
with -Wall -Wextra -Werror and undefined-behavior sanitization, and three
CPU schedule-model cases). The C++ geometry helper and all three new test
files match their locally tested Git blob identities. The GPU test file
also passed syntax compilation and pytest collection, with all 23 tests
skipped in the CPU-only environment. Remote structural checks confirmed
rank validation before size access, device guards before property lookup,
geometry checks before output allocation, the idle-lane arithmetic guard
and four masked stores with the existing two clamped weight load sites.
The selected per-tile checks are evaluated before launching, after output
allocation. No complete HIP translation unit was compiled and no native
GPU operator ran. Earlier cumulative CPU regression evidence was not
rerun in this stage.

After a clean candidate native build, run the new direct tests alongside
the existing workspace and upstream tests. Run the fragmented large-K
case in a separate process on an isolated qualification GPU with an
external timeout/watchdog; a timed-out GPU kernel can require device
recovery, so do not use the production service. Record FP16/BF16 results
and actual backend selection; extend random-input tolerances, graph replay,
multi-stream and multi-device qualification. For example, on the qualified
test host (not in this CPU-only session):

```sh
python -m pytest -q tests/c2o_gpu/test_direct_native_contract_gpu.py -k 'not fragmented_single_workgroup'
timeout --signal=TERM --kill-after=30s 180s python -m pytest -q tests/c2o_gpu/test_direct_native_contract_gpu.py -k fragmented_single_workgroup
```

These changes deliberately reject previously unchecked direct geometries
and bias layouts rather than attempting unsafe execution. Remaining
qualification includes the wider native operator family (quantized
wvSplitK, wvSplitKrc, SWMMAC and collectives), architecture-specific
kernel coverage, inactive-wave/LDS barrier behavior, direct error
handling, attention scratch/reduction bounds and performance. Wave32
fallbacks and stricter direct contracts need upstream compatibility
testing, including existing benchmark callers. Do not characterize the
whole native ABI as hardened or measured. A fresh native build of the
exact candidate remains mandatory.

## Attention scratch, page-table and split-K reduction safety — 2026-12-13

- `c0376bdcf81af9c656810217c82d16ff4e8b2082`: validate the three
  packed FP32 split-K scratch buffers before core unified attention
  selects the 3D launch. Require matching query rows/head/segment
  geometry, value-head padding, device, dtype and contiguous layout.
  Bound the segment/padded-head reduction extent and int32 inner
  offsets. Reject overlapping writable scratch byte ranges and
  conservatively reject scratch sharing any live Q/K/V/output storage.
  Incompatible scratch selects 2D without using the scratch. This is
  not a general validation of all query, KV-cache or metadata tensors.
- `814b31338df41b97c05ca9723bac49ea4c036b90`: use a shared masked
  physical-page lookup for core, DiffKV and INT4 attention. The prior
  vector lookup was unmasked even when KV loads were masked; a tile
  wider than the final valid page could read a page-table entry beyond
  the live sequence. Shared split layout widens sequence arithmetic
  and defines zero active segments with nonzero divisor for empty
  sequences. DiffKV/INT4 producers now use that same layout with the
  whole-sequence split, matching their reducers. Core and DiffKV
  reducers share the stable scalar weighting and safe denominator;
  load partial outputs only for valid segments rather than multiplying
  potentially unwritten or nonfinite empty partials by zero. The
  helper retains NaN sums for otherwise active segments; this does
  not establish NaN propagation in every producer or compiled kernel.
  DiffKV also rejects graph-padding query indices before scratch
  access. INT4 uses the core reducer.
- `b2428810da95c034297e5f2b8e0e6ad3adb9158b`: apply the packed scratch
  check to DiffKV and INT4. Size DiffKV partial-output allocation
  and C2O per-builder scratch budget by the padded V head dimension
  instead of allocating by Q/K head size then replacing the allocation.
  Normalize string devices; resolve indexless CUDA devices to the
  current accelerator. Keep the existing builder segment choices,
  tuning tables and stock minimum segment count.
- `46a9b593497029a90108fa568269c6994e204e6f`: add 12 deferred gfx90a
  tests with real-kernel launch recording. Eight FP16/BF16 cases
  compare 16 segments, 256 segments and 2D against a CPU reference
  (17 to 32769 KV tokens, single-query and multi-token verify,
  full/sliding window); two malformed scratch cases require 2D
  fallback without writes to scratch; two DiffKV cases cover smaller
  and larger V heads.

### Ownership and evidence

Upstream gpu/attn_utils.py creates metadata builders per microbatch;
the shared backend workspace hook is described as serially consumed
on the compute stream. Triton split-K scratch is allocated on each
builder, not acquired from that shared hook. Retain persistent
builder-owned scratch rather than introducing per-invocation GPU
allocations. This does not establish that arbitrary concurrent
external calls with the same scratch are safe. Test distinct buffers
on concurrent streams, independent graph captures/replays and actual
draft/target and microbatch coordination on the qualified runtime.

Executed the new targeted suite locally with Python 3.13.5,
PyTorch 2.10.0+cpu and pytest 9.0.2:
47 passed, 12 skipped. Of the passes, 27 use real CPU tensors for
scratch shape/storage contracts, 17 execute the exact extracted
Triton helper bodies with CPU tensor/masked-load test doubles, and
three check device normalization with mocked accelerator properties.
The helper/test blob identities and the 3000-byte helper source
excerpt fingerprint (4954b8327380f94f, FNV-1a-64) were matched before
committing. Python compileall passed on the locally reconstructed
helper/test files. Remote source checks confirmed the three launchers
use the scratch and masked page helpers, both reducers use valid
segment masks, the three producer paths use the shared layout, and
DiffKV no longer reallocates its partial output in a subclass
constructor. The full vLLM modules and upstream test suite were not
imported/executed locally; no Triton lowering, HIP build, GPU
numerical result or benchmark was obtained. All 12 new GPU cases
were collected and skipped.

The scratch guard adds per-launch host metadata/storage checks and
conservative alias rejection. No synchronization or GPU allocation
is introduced by the check; host latency, compile/fake-tensor
compatibility and the effect of fallback must be measured. The
widened segment layout may also affect generated GPU code; qualify
the actual pinned Triton compiler. The C2O scratch limit remains
per-builder and does not reduce the baseline; it is not a global
memory limit. Do not claim that malformed block-table contents,
invalid query metadata, every auxiliary tensor alias, non-power-of-two
GQA grouping, quantized-cache paths or arbitrary concurrent use have
been exhaustively validated. Actual graph and numerical qualification
remain required. The 12 new GPU cases are deferred and must be run
with the exact candidate build, alongside the earlier GPU cases
and upstream attention suite. Test INT4/FP8, non-power-of-two GQA,
batch-invariant and graph paths explicitly; extend long-context
coverage to the historical 240K target.

## Reduction-counting GEMM and QuickReduce IPC safety — 2026-12-13

- `f5949f6d8231f4ffecdf64f01fecaf926dd5fb6e`: validate gfx950
  wvSplitKrc geometry, dtype, device, bias, aligned logical strides,
  rounded activation extent, CU count, grid and workspace sizes.
  Preserve the conservative CU/shard selection policy, launch the
  useful workgroups, clamp padded activation reads to the last
  logical activation row, and place the workgroup readback barrier
  outside the conditional on output-tile validity. Replace stream-keyed
  persistent scratch slots with invocation-owned zeroed partial and
  counter buffers, including graph allocations. The old warmup hook is
  retained as a no-op. Python selection and existing tests were updated.
  The new geometry and ownership paths target gfx950, not gfx90a.
- `0874714af807612a76759e2a87529013c5abeacd`: separate QuickReduce's
  maximum message byte count from its per-phase IPC allocation stride.
  Bound the two phases by physical workgroup slots and full-precision
  tile bytes, not by the full message capacity. The 2 GiB default message
  limit is unchanged; at 1216 physical workgroups of 32768 bytes the
  two data phases total at most 76 MiB (excluding flags and pointer
  tables), compared with the former default 4 GiB data allocation.
  Round small capacities to whole tiles, bound codec transmissions,
  validate ranks, codecs, alignment, disjoint native buffers, device
  and exact CPU IPC handle metadata. Track ownership and partial
  initialization; close imported handles using the host pointer list,
  on the owning device, and restore the caller's device. This is a
  calculated allocation bound, not measured GPU memory or throughput.
- `a5883318b0a2aecf52402fdd6969af37479a79ab` and
  `ddd15894f819fe189298c97f909c9e2ee98ea6a7`: bind Python
  QuickReduce initialization to the requested device, check capability
  and configuration agreement among participating ranks before opening
  IPC, exchange allocation/export/open outcomes, and close partially
  initialized objects even when disabled. Enforce byte capacity,
  matching dtype/shape/device, contiguous aligned layout and disjoint
  output in direct calls; conservatively reject formerly weak-contiguous
  layouts. No per-collective consensus or synchronization was added.
  Existing QuickReduce architecture eligibility is retained; this does
  not enable or qualify QuickReduce on MI250.
- `f206d3537b51fe4e89fc940ef9619dcff4fa3189`: compare actual
  Python reduction-counting geometry selection against the C++ helper,
  and exercise the extracted QuickReduce host lifecycle using mocked
  HIP allocation, IPC and device operations, including fault injection.

### Offline evidence and limits

33 new targeted host/CPU test cases passed: 29 QuickReduce Python
policy cases using CPU tensors and mocked distributed/IPC operations,
one UBSan reduction-counting geometry case, one UBSan QuickReduce
allocation/byte-contract case, one Python/C++ dense geometry parity
case (14,256 combinations), and one UBSan fault-injected host lifecycle
case. The additional reduction-counting structural unittest could not
be executed locally against the full source tree; its source predicates
were checked directly against the exact committed remote sources.
The tested helper and test blobs were matched before advancing the
branch; extracted Python and native host source fingerprints were
also matched. These are scoped tests, not a complete vLLM import,
HIP translation-unit compilation or multi-process collective run.
No GPU numerical, memory or latency measurements were obtained.

The new allocation scheme requires all communicator participants to
use compatible binaries, capacities, codecs and collective order.
Startup agreement assumes every rank enters the constructor on the
same group. Rank-local runtime fallback, concurrent independent graph
replays, flag wrap, FlyDSL internal failures, stale native handles and
actual HIP cleanup failures remain unqualified. The caller must quiesce
all ranks and retire graphs before destroying a communicator; local
device synchronization alone cannot establish remote quiescence.
Validate the exact candidate native build, actual IPC failure behavior,
repeated communicators with different capacities, device restoration,
TP2/4/8, all supported codecs, small/large and boundary messages,
graph replay and multi-stream behavior with the upstream distributed
suite on isolated qualified hardware. Test rank mismatches and failure
paths with a watchdog. For gfx950, qualify fragmented output tiles,
padded activations, large K, independent graph allocations and
multi-stream execution; measure allocation/zeroing overhead versus
the old pool. The remaining quantized wvSplitK and SWMMAC native paths,
MI250 collective qualification and non-power-of-two GQA still need
separate review. Do not promote or reuse upstream native artifacts.

## Quantized skinny GEMM and SWMMAC contracts — 2026-12-13

- `3d06bfcdf126f7e78d12912cfa9da652c0561e26`: add a standalone
  overflow-safe geometry/address contract for quantized skinny GEMM.
  Validate FP8 wvSplitKQ's guarded device and exact supported architecture
  before choosing the FP8 encoding, positive dimensions, strides, aligned
  vector loads, launch dimensions, dense output, scalar FP32 scales,
  bias broadcasting and disjoint caller-supplied output byte ranges.
  Preserve supported padded activation/weight rows. Both FP8 LDS
  staging loops stop at the last logical activation element instead of
  assuming padding exists after the final row. SWMMAC validates int64
  dimensions and bias shape before narrowing, geometry and alignment,
  and actual gfx1200/1201 wave32 properties. Existing tile choices remain.
- `7240f459abdfb227a1515874b2528ff0eb3fab08`: validate INT4/INT8
  ranks before native API dispatch, guard the operand device before
  architecture checks, validate positive CU/grid and indexing bounds,
  packed integer row widths/strides, scale and zero-point metadata,
  activation and weight alignment and bias broadcasting. Remove
  first-device static INT4 predicates. Fix the INT4 broadcast bias row
  stride (Bx rather than M) in both kernels. In the medium INT4 kernel,
  keep monotonic output tile indices, clamp final weight/scale/zero-point
  row reads and mask stores, including M smaller than the selected tile.
  These changes do not alter the existing tuned tile-selection tables.
- `475524bc5ab629e2f7eae5691405e5b0594edc0b`: add common Python
  quantized eligibility and actual-device CU selection, and wire it into
  FP8 scaled MM, RDNA hybrid W4A16, W8A16 and SWMMAC dispatch. Retain the
  existing fallback backends and tuning thresholds for inputs outside
  the new native contract; fallback support still depends on the
  actual backend and input. Use exact RDNA architectures present in
  the skinny GEMM CMake target list, excluding gfx1250. No new native
  architecture support is enabled. INT4/INT8 and SWMMAC remain distinct
  from the gfx90a-specific C2O optimization paths. The existing
  CPU-only INT8 shape-dispatch test mocks the new native eligibility
  so it continues to isolate shape routing.
- `cb403b3c60206135e14fd032041e56fd06aa1679`: add 16 deferred
  architecture-specific GPU cases: six INT4 tiny/fragmented output
  and per-row bias numerical cases, two INT8 padded-weight and invalid
  grid cases, two FP8 padded logical-storage cases, four malformed
  FP8 direct output/input cases and two SWMMAC numerical/invalid-bias
  cases. The FP8 output alias test checks the native operator directly.

### Scoped local evidence and limitations

19 targeted host/CPU tests passed: one standalone C++17 contract test
compiled with warnings-as-errors and undefined-behavior sanitization,
three CPU INT4 tail/bias indexing-model tests and 15 Python eligibility
tests with simulated accelerator properties and tensor metadata. The
four offline cases were rerun against the final native contract header,
including explicit RDNA allowlist checks. The helper and test Git blob
identities were matched against the tested local files. Python syntax
compilation passed for the locally reconstructed new helper/test files.
The new GPU test file collected successfully: 16 skipped on the CPU-only
host. No full vLLM import, upstream suite, HIP translation unit,
Triton compilation, GPU operator execution or performance measurement
was completed here.

The native geometry limits are deliberately conservative. Some direct
calls that were previously accepted without validation (including empty
optional bias tensors, unsupported architectures, unusual strides and
oversized grids) now fail explicitly or take the existing Python fallback.
Host eligibility checks, additional address metadata inspection and
fallback selection can affect latency. The new native and Python
contracts must be qualified against the exact candidate binary and actual
hardware. Run the deferred tests and upstream FP8/RDNA quantization
and skinny GEMM suites on each supported architecture, with allocator
bounds checks where available, plus random-input numerical tolerances,
graph replay and performance. The new 16 cases require CDNA3/4 or
supported RDNA hardware rather than MI250 alone; do not infer their
qualification from a successful gfx90a build. The previous 33
reduction-counting/QuickReduce host passes and earlier cumulative
evidence were not rerun in this stage.

Further independent review is still required for non-power-of-two GQA,
graph scratch/collective ownership, exact native artifact identity,
remaining upstream build/ABI and dependency-closure gates, and
static performance opportunities. The candidate must not be promoted
based on these scoped host tests.

## Non-power-of-two GQA and approved native identity — 2026-12-13

- `73c503b782b5970a7ee0fa97452debd296276c2f`: core, DiffKV and
  INT4 Triton attention now mask residual dot-tile lanes when BLOCK_M
  is not divisible by the number of query heads per KV head. For a
  seven-head group and BLOCK_M=16, the final two lanes previously
  belonged to the next query block and could duplicate its writes to
  output and split-KV scratch. The shared helper assigns only
  BLOCK_Q * num_queries_per_kv lanes to each block, keeping existing
  tile choices and head mapping. The shared tile-loop bounds now use
  BLOCK_Q-1 rather than the residual dot-tile position. Reject
  nonintegral/zero query groups and inconsistent K/V/output head
  counts before dispatch. Core and INT4 QQ-bias loads mask invalid
  query rows and use logical column count rather than row stride.
  QQ-bias must be a same-device 2D matrix covering max_seqlen_q with
  contiguous columns and a nonoverlapping row stride.
- `5a37cfc604e06140460630088f6705d435daddf2`: add
  tools/c2o_native_identity.py with unapproved draft inventory and
  separately approved manifest verification. Bind the manifest to the
  actual checkout commit/tree and a declared externally reviewed
  build-provenance record digest. Check tracked checkout cleanliness
  and Git index flags, and exact regular native file membership,
  size and SHA-256 within vllm/. Include ELF executables, extension
  libraries, versioned shared libraries and known code-object suffixes;
  reject symlinks and special files. Resolve mandatory extension paths
  through the standard extension loader without importing them.
- `73270d5b2842fe28d6847f73dbbd4a0b49958135`: require native identity
  approval before the runtime preflight imports torch or vLLM.
  Preserve reference package and gfx90a device checks. Require the
  resolved _C_stable_libtorch, _moe_C_stable_libtorch and _rocm_C
  extension origins to match the approved paths after import. The
  existing foreground launchers inherit this gate; their --check mode
  remains launch-policy-only.
- `602f1a19dc26da2cea8109bd2aa4bcd17995639d`: eight deferred gfx90a
  numerical cases for group sizes 3 and 7, two KV groups, FP16/BF16,
  seven query tokens crossing block boundaries, core and asymmetric
  DiffKV heads. Compare 2D, 16 and 256 segments with a float32 CPU
  oracle, record actual kernel launch selection, and cover padded
  logical QQ-bias rows in core attention.

### Local evidence and remaining qualification

77 new targeted CPU/host cases passed: 53 GQA and QQ-bias layout tests
(actual extracted helper arithmetic and masked-load test doubles with
CPU tensors; real host layout validation), 20 native identity tests
using temporary Git repositories and synthetic binary fixtures, and
four preflight approval-order/origin tests using simulated GPU imports.
The existing 13 runtime preflight cases also passed again. Combined
targeted totals: 90 passes and eight GPU skips. The new GPU file
collected successfully; no actual GPU execution occurred. The tested
Python source/test blobs matched the committed Git blob IDs, and the
two extracted Triton helper bodies matched the local source fingerprints
(FNV-1a-64 f5e845e551cf7711 and 8bfda3b1ea9bfd3d). Local compileall
passed on the reconstructed helper/test files; no full vLLM module
import, full source-tree syntax/lint run or Triton/HIP compilation was
performed. Earlier regression totals are historical evidence.

The native identity manifest is mandatory for real launcher/preflight
execution. See C2O_SUPPLY_CHAIN.md section 14 for the operator procedure.
It enforces independently approved bytes in a trusted, quiescent
checkout; it is not a signature, verified build attestation, a complete
runtime filesystem or dynamic-loader closure check. The provenance digest
is a binding to an externally reviewed record, not a claim that the
verifier read or authenticated that record. It does not certify untracked
generated Python, third-party libraries, system/driver code, JIT caches
or protect against a concurrent writer after the check. Use a trusted
interpreter, Git executable/configuration, approved runtime environment
and immutable checkout/manifest during launch and serving. A genuine
candidate native build, reviewed provenance and separate owner approval
are still required. Do not use a newly generated local digest as a
substitute for independent approval.

Qualify GQA multi-block numerics, INT4/FP8 cache paths, QQ-bias callers,
tensor-descriptor and graph replay behavior with the exact compiler;
measure host and kernel overhead. The eight new GPU cases do not test
INT4 directly. Distributed graph ownership and collective ordering,
dependency closure, native compilation, complete provenance, external
CI and performance remain open. No promotion or release is implied.

## Qualification gates (all pending unless separately evidenced)

1. Validate the exact upstream tree and all retained C2O blobs; run syntax,
   lint, CPU tests and upstream attention/GEMM/runner regression tests.
2. Source correction of the pad and split-K caches is complete, and targeted
   CPU host-wrapper tests passed. Execute native multi-stream, independent
   graph-replay and multi-device tests; measure graph memory and performance.
   Do not enable these levers in production until qualification passes.
3. Verify bias, dtype, noncontiguous layouts, mixed shapes, architecture
   fallbacks and the direct operator contracts; execute the new direct
   native test suite with an isolated watchdog for the fragmented
   large-K case. Compare numerics and performance against upstream.
4. Run the 12-case gfx90a attention and eight-case GQA qualification suites and the
   upstream attention tests, verify 16/256 segment A/B, 2D prefill and
   3D speculative verification, partial page and sliding-window
   boundaries, batch-invariant/quantized-KV paths, scratch reuse and
   graph replay, long-context graph/eager selection and DP synchronization.
5. Build the exact corrected candidate against the pinned reference
   ROCm/PyTorch/Triton/native extension ABI. Do not reuse v0.33.0 or
   unmodified upstream native binaries; the candidate has C++ changes.
   Review build provenance independently, approve the native identity manifest,
   and enforce it through preflight. Verify complete runtime/ABI closure separately.
6. Validate the new server CLI and launcher flags, TunableOp fingerprint,
   collective/NCCL settings and both historical TP8 production profiles
   on MI250. Benchmarks in FORK.md are historical, not candidate results.
7. Inherited workflow source review and isolated C2O workflow are complete;
   verify actual Actions settings and a real workflow run, plus account
   credentials, collaborator/deploy-key controls and owner-only rules.
8. Promote only after qualification, by a normal fast-forward from c2o to
   the reviewed merge descendant. Do not publish new release tags yet.
