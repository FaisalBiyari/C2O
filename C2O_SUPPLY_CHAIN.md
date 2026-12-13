# C2O supply-chain and serving qualification

Status: experimental integration branch only. This document is a source-input
inventory and qualification plan, NOT a resolved lock, SBOM, or approval to
deploy. Date: 2026-12-13.

## 1. Pinned source inputs

Upstream vLLM commit: `cd6fd0b56734ff613cbba68317ad663b8c0e6b64`.
These upstream inputs were read from the integration tree; the identifiers are
Git blob SHA-1 values, not wheel SHA-256 hashes.

| Input | Git blob |
|---|---|
| requirements/common.txt | af55003ad8d5cfdcf17da79539ef187b5d12778c |
| requirements/rocm.txt | f046334159f7f09ee8e74dc6e45830bccfc0b85c |
| pyproject.toml | a2fb37e8721c71d31acbdd9384562bb1f2e6a156 |
| docker/Dockerfile.rocm_base | db4a4df92bfe7e24d008eb802483f3392aaafc98 |
| docker/Dockerfile.rocm | 55688fa27fa624bbc6482f8d7288abf5d2ad4dbb |
| CMakeLists.txt | 3633f09c48dedadf2dc711f77a881980ff1fbe4d |
| setup.py | 5625d56b88cd4147c7942923b62ea9c58d1a27fe |

Target: Linux x86_64, CPython 3.14, gfx90a, ROCm 10.1.0. The Dockerfile
specifies torch 2.14.0+rocm10.1.0, torchvision 0.29.2+rocm10.1.0,
torchaudio 2.11.1+rocm10.1.0 and triton
3.8.0+git669b31ac.rocm10.1.0. It selects device-specific extras for torch,
torchvision and ROCm. These are reference inputs, not evidence of a
successful dependency resolution or installed runtime.

Other native inputs include ROCm runtime commit
`4baa0670543683461635633d59c1f665c82a9fd8`, the separate Triton kernels
source revision `3ef5021860f07f76820cce2e4c8e92d5e834bf39`,
FlashAttention abbreviated revision `4a948e9c`, AITER tag
`v0.1.31.post1`, and MORI tag `v1.2.4`. Resolve all abbreviated
references/tags and their submodules to full commits and archive hashes
before approving an acquisition. Do not infer gfx90a support for optional
components merely from upstream's overall architecture list.

## 2. Advisory review and remediation

The ROCm runtime constraints intersect at setuptools >=78.1.1,<80.0.0.
The base image also uses setuptools<80, and the generic build-system
constraint in pyproject.toml is >=77.0.3,<81.0.0. Upstream explicitly
defers the GHSA-h35f-9h28-mq5c correction.

- [GHSA-h35f-9h28-mq5c / CVE-2026-59890](https://github.com/pypa/setuptools/security/advisories/GHSA-h35f-9h28-mq5c):
  affected versions below 83.0.0; fixed in 83.0.0. Reported impact is an
  exclusion bypass when creating source distributions on macOS filesystems.
- [GHSA-xmj3-9gf7-h52w](https://github.com/pypa/setuptools/security/advisories/GHSA-xmj3-9gf7-h52w):
  affected versions >=38.2.2,<84.1.0; fixed in 84.1.0. Reported impact is
  path escape on Windows through legacy wheel-to-egg installation.

Both ranges intersect the pinned version range, but neither cited issue
establishes remote Linux inference exploitation. Keep 83.0.0 and 84.1.0 as
isolated remediation research candidates, with 84.1.0 covering both cited
fixes. Do not change version ceilings in the active build without testing
the real build backend, setuptools-scm/rust, Triton, native wheel packaging,
and dependency metadata. No advisory exception or security-clean verdict
has been approved.

TileLang 0.1.15 and apache-tvm-ffi 0.1.12 are coupled explicit requirements.
Newer FFI releases exist, but an archive's existence is not evidence that
it is compatible with TileLang or that a CVE applies. Require exact wheel
metadata and ABI testing; do not independently bump these pins.

## 3. Acquisition and verification gates

Package-index DNS/network access was unavailable in this execution
environment (PyPI, AMD's index and GitHub were not resolved by the local
runtime). The full transitive closure, archive SHA-256s, package availability,
and comprehensive vulnerability scan remain **blocked**, not passed.

1. Use a disposable clean Linux x86_64 Python 3.14 qualification environment,
   distinct from the existing MI250 service. Record the resolver/tool versions,
   target marker environment, selected extras and upstream commit.
2. Resolve runtime and build-time closures separately. Preserve upstream
   constraints for the reference experiment; evaluate remediation in a
   separate candidate closure. Resolve all optional native components required
   for the actual build, including transitive native/source prerequisites.
3. Assign approved package origins explicitly: AMD's reference wheel index for
   its ROCm-specific packages, and an approved PyPI/source origin for other
   packages. Do not use unconstrained competing indexes or unsafe-best-match
   across them. Acquire the actual target wheels, verifying hashes against
   independently obtained trusted repository metadata. For source archives,
   record commit, source hash, signatures/provenance and reproducible build
   inputs. Do not execute downloaded build hooks until reviewed.
4. Prepare a manifest with one approved wheel per distribution for the target.
   Do not generate an allegedly approved manifest merely by hashing whatever
   is already present in the directory. The manifest is separate from the
   wheelhouse and must be independently reviewed and immutable.

Example schema (illustrative; replace with real verified metadata):

```json
{
  "schema_version": 1,
  "wheels": [
    {
      "filename": "example-1.0-py3-none-any.whl",
      "name": "example",
      "version": "1.0",
      "sha256": "<64 lowercase hex digits from trusted metadata>",
      "source": "https://approved.example/example-1.0-py3-none-any.whl"
    }
  ]
}
```

```sh
python tools/c2o_verify_wheelhouse.py /path/to/wheelhouse /path/to/approved-manifest.json
```

The verifier checks exact wheelhouse membership, rejects symlinks, duplicate
packages and credential-bearing source URLs, hashes every wheel, checks
filename and METADATA identity, and exports Requires-Python and Requires-Dist.
It does not download or import wheels. It is a deliberately limited gate:
it does not prove manifest provenance, tag compatibility, RECORD contents,
closure completeness, archive safety in every respect, or security.

5. Evaluate the exported dependency metadata, environment markers and extras
   to prove closure completeness; check Requires-Python and wheel tags against
   the target, and audit RECORD hashes and native libraries/code objects.
   Screen all exact distributions and native/system packages against a dated
   advisory database; review every finding and create the SBOM.
6. After approval, install only the verified wheelhouse with a reviewed,
   complete requirements lock containing exact versions and hashes, using
   pip --no-index --find-links with --require-hashes and --only-binary=:all:
   for wheel-only installs. Validate with pip check and the native preflight.
   Pin all build tools as well; use a separately qualified native source
   build with PYTORCH_ROCM_ARCH=gfx90a. Reject old v0.33.0 extension overlays.
   Capture build logs, library linkage, gfx90a code-object coverage, artifact
   hashes and provenance; repeat the build to assess reproducibility.

## 4. Candidate serving policy

Commit `82972ccc62d8a37fe6f33ff3da9ab73496965255` replaces both historical
shell launchers with thin executable wrappers around tools/c2o_launch.py.

- Foreground execution via the pinned checkout's supported serve CLI; the
  terminal or service manager owns the process. No detached nohup process,
  predictable /tmp PID/log files, arbitrary kill or silent log truncation.
- Require an existing local model directory; set HF/Transformers offline
  flags and disable usage telemetry. These are library settings, not a
  network sandbox. Local model code requires an explicit trust opt-in.
- Only 127.0.0.1 or ::1 are accepted. API keys do not authenticate all
  upstream endpoints (including /invocations). Expose via an independently
  authenticated reverse proxy or an appropriately secured SSH tunnel.
  VLLM_API_KEY remains an environment variable, never a launcher argument.
- Require the native preflight with eight visible gfx90a devices. Preserve
  the operator's GPU visibility mask rather than overriding it.
- Default baseline uses 16 attention segments and disables custom GEMM,
  eager-threshold and phase overrides. The historical TP8 geometry remains:
  MTP2/C1 and no-MTP/C3, BF16, 262144 context, 16384 batched tokens.
  C2O_EXPERIMENTAL_TUNING=1 opts into experimental C2O levers and the
  historical NCCL/HSA profile (LL for MTP, Simple for no MTP).
- Disable TunableOp and refuse experimental force-MM in this launcher
  until a new cache is qualified. Preserve the historical cache untouched.

Examples after native build and model preparation:

```sh
MODEL=/path/to/local/model ./examples/serve-tp8-mtp2.sh --check
MODEL=/path/to/local/model ./examples/serve-tp8-nomtp-c3.sh --check
# For hardware qualification only, with independently approved identity:
export C2O_NATIVE_MANIFEST=/approved/native.json
export C2O_NATIVE_MANIFEST_SHA256="$APPROVED_NATIVE_SHA256"
MODEL=/path/to/local/model ./examples/serve-tp8-mtp2.sh
MODEL=/path/to/local/model C2O_EXPERIMENTAL_TUNING=1 ./examples/serve-tp8-nomtp-c3.sh
```

--check verifies launch policy only; it neither imports vLLM nor runs the
native gate. Real CLI parsing, endpoint behavior, worker shutdown, graph
capture and throughput are not yet tested on the reference stack.

## 5. Actions review

Inspected source of all 23 inherited workflow YAML files at the pinned tree.
The upstream automation generally gates jobs on vllm-project ownership or
the exact upstream repository. Three workflows contain fork-runnable jobs:

| Workflow | Risk / disposition |
|---|---|
| buf.yml | PR checks; checkout does not explicitly disable persisted credentials |
| ci-command-tests.yml | PR checks; downloads external tooling, checkout credentials disabled |
| proto-crate.yml | PR checks, manual dispatch and proto-v tag checks; release publication is upstream-gated |

Several upstream caller workflows refer to reusable workflows using mutable
@main. Upstream self-hosted runners, write permissions, external release
dispatch and secret-consuming jobs are not approved for C2O operation.
Do not register a self-hosted runner or broadly enable inherited workflows.
A source review is not verification of actual repository Actions policy.

Commit `aba6dc960f1ac63b4416d978ea52574f088234b4` adds
.github/workflows/c2o-offline.yml, with owner-repository guard, push-only
branch/path filters, hosted ubuntu-24.04 runner, read-only contents permission,
five-minute timeout, SHA-pinned actions/checkout (verified commit
3d3c42e5aac5ba805825da76410c181273ba90b1), disabled persisted credentials,
and no downloaded Python dependencies or secrets. It runs only the stdlib
tests and targeted syntax checks, not the PyTorch/ROCm suite.

Repository-wide Actions permissions could not be read through the available
GitHub connection. Workflow lookup returned 404 and no push run was returned
for the workflow-adding commit at the time of inspection. Remote CI is
**unverified**. No repository-wide settings, owner-only rules or bypasses
were modified. On an authorized host, review Actions permissions and allow
only approved immutable actions, then verify an actual C2O workflow run.
Do not weaken owner-only protections to achieve automation.

## 6. Actual local evidence

- Launcher tests: eight stdlib unittest cases passed; both executable
  wrappers passed Bash syntax and --check validation.
- Wheel verifier tests: 12 synthetic wheel cases passed. These use generated
  fixtures, not real dependency wheels.
- Combined local command:
  `python -m unittest discover -s tests/c2o_offline -v` — 20 passed.
- Python syntax compilation of the four new test/tool files passed.
- Exact Git blob identities of all four launcher files and both wheel
  verifier files were checked against locally tested content before their
  commits were applied.
- No accelerator, real dependency acquisition, native build, new vulnerability
  database closure scan or remote CI pass was established.

The previous 68 CPU cases and nine GPU skips are prior-stage evidence, not
rerun in this stage. All native and performance gates remain open.

## 7. Extended dependency and archive qualification — 2026-12-13

### New verification layers

- `c1a2266c1e1a9a8cab419e3258c6fe9d2b88a3ae`: `tools/c2o_verify_records.py`
  rechecks the approved outer SHA-256 on the opened regular-file descriptor
  and streams every recorded ZIP member to verify its SHA-256/384/512 and
  uncompressed size. It rejects missing/duplicate RECORD entries, path
  aliases, symlinks, special/encrypted members, file/directory collisions,
  weak digests and unsupported legacy signature members. No extraction.
- `9149ef29791f2185a1de76d9b8c4c855a46d9860` and
  `c0a15e77378be2647f762cf3b4ee5aa17eeb160c`:
  `tools/c2o_verify_closure.py` additionally checks filename and WHEEL tags,
  Requires-Python, version ranges, markers, recursively activated extras and
  dependency reachability. Direct URL requirements and orphan wheels are
  rejected. Explicitly review runtime/build root lists separately. Run with
  reviewed packaging 25.0 or compatible qualified version, on actual Linux
  x86_64 CPython 3.14, not the local Python 3.13 test host. The target's own
  sys_tags determine compatibility. This tool validates a selected closure;
  it does not resolve missing packages, verify publisher identity, or approve
  an installation. Keep the manifest and wheelhouse in a private immutable
  acquisition directory throughout verification; do not modify files between
  verification passes.

```sh
python tools/c2o_verify_records.py /path/to/wheelhouse /path/to/approved-manifest.json
python tools/c2o_verify_closure.py /path/to/wheelhouse /path/to/approved-manifest.json /path/to/approved-roots.json
```

The roots file is a JSON list of explicitly reviewed PEP 508 requirement
strings, not an automatically approved export of the research inventory.
Use separate wheelhouses/manifests for different build stages or candidate
closures. The closure check admits explicitly selected prereleases when they
satisfy the declared specifiers; any such selection still requires review.

### Exact source inputs and candidate archives

`qualification/c2o_reference_inputs.json` records the exact source blob
identities and 61 common + 19 ROCm + 5 reference-stack requirement statements,
nine pyproject build requirements, and separate Docker stage build inputs.
These are requirement statements (including conditional alternatives and
overlapping constraints), not counts of unique resolved packages. Fourteen
native source references were resolved to full commit and tree identities
through the GitHub commit API, including the Mamba and causal-conv1d source
revisions; the latter default to gfx942/gfx950 in the pinned Docker stage,
not a verified gfx90a build. Archive hashes, recursive submodule closure,
signature verification and actual device support remain open.

`qualification/c2o_observed_wheels.json` records four PyPI-published wheel
SHA-256 values. PyPI reports publishing attestations for TileLang 0.1.15
and TVM-FFI 0.1.12; no provenance was listed for the two setuptools research
wheels. Their archive bytes and attestations were not independently obtained.
The locally installed packaging 25.0 accepted the four selected filenames
under synthetic standard CPython 3.14 manylinux x86_64 tags; it rejected the
separate cp314t free-threaded FFI wheel. Tag acceptance is not native ROCm
compatibility. See the recorded release page URLs for publisher observations.

### FFI compatibility and setuptools remediation

The TileLang 0.1.15 PyPI publishing commit
[ a35f8dd ](https://github.com/tile-ai/tilelang/blob/a35f8ddf45eba16c21211ec8822d56ce5363036f/pyproject.toml)
(pyproject blob da97822da2fd696ab916d301adc21304158d8dfe) declares
apache-tvm-ffi>=0.1.11,<0.1.13 and activates torch-c-dlpack-ext only for
Python <3.14. The pinned FFI 0.1.12 fits the constraint; 0.1.13.post3,
0.1.14.post1, 0.1.15.post2 and 0.1.16 do not, as confirmed by local PEP 440
specifier evaluation. Do not treat these newer FFI versions as drop-in
replacements. Inspect actual wheel metadata and qualify the native FFI ABI
and ROCm source build; upstream's own ROCm instructions note CUDA-specific
DLPack wheel linkage pitfalls. The observed FFI publishing commit is
[59da4c0](https://github.com/apache/tvm-ffi/blob/59da4c0b82af0d499dae34bd89ef010f64d3ff45/pyproject.toml)
(pyproject blob 8048be22490c9a73a48d0d7d55467d01a2615e53).

Both setuptools 83.0.0 and 84.1.0 source tag commit/tree identities were
resolved and wheel SHA-256 values observed. Local specifier evaluation confirms
neither satisfies the active common, ROCm, generic build or Docker base/dev
ceilings. The NIXL build stage separately installs setuptools>=80.9.0 after
inheriting the dev image. This is a stage transition, not a consistent single
environment constraint. The pinned TileLang ROCm installation instructions
also retain a <80 ceiling for base-image compatibility. Qualify the actual
build paths separately before relaxing any ceiling. Advisory references:
[GHSA-h35f-9h28-mq5c](https://github.com/advisories/GHSA-h35f-9h28-mq5c),
[Debian CVE-2026-59890 tracker](https://security-tracker.debian.org/tracker/CVE-2026-59890),
[GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w).
The original macOS advisory page still reports no patched version in the
retrieved snapshot, whereas the CVE tracker identifies 83.0.0 as fixed.
The Windows advisory identifies 84.1.0 as fixed. Platform scope matters;
neither constitutes a demonstrated Linux inference vulnerability. No patched
wheel was installed or actual build-backend compatibility established.
The current upstream Dockerfile also uses a mutable uv bootstrap script and
unsafe-best-match index selection; do not use those as a qualified acquisition
path. No active dependency constraints, upstream Dockerfiles or tuning
profiles were changed during this stage.

### Actual local evidence

Local Python 3.13.5, packaging 25.0, pytest 9.0.2, CPU-only environment:

- 15 new RECORD synthetic archive unittest cases passed.
- 17 new closure synthetic metadata pytest cases passed, including the
  extra-marker root sentinel regression.
- Syntax compilation of the new tool/test files passed. The exact source
  and test Git blob IDs were checked against the locally tested files
  before applying the commits. One unreferenced candidate commit with an
  extra blank line in the test file was not applied; the corrected commit
  matches the tested blob.
- The closure CLI correctly refused the local Python 3.13 interpreter.
- Local package index/GitHub DNS remained unavailable. Public web metadata
  retrieval is not a download or independent archive verification.
- GitHub reported no runs for this branch when checked; CI remains
  unverified. Prior-stage tests were not all rerun.

All full dependency acquisition, native binary inspection, real
ROCm/Python 3.14 closure and setuptools compatibility experiments,
comprehensive vulnerability screening, SBOM, and GPU qualification
remain outstanding.

## 8. Native inspection, build comparison and wheel SBOM — 2026-12-13

Three new offline tools are available. Run them on independently approved,
immutable inputs in a disposable, least-privilege Linux qualification
environment. Do not interpret a locally calculated hash of an unknown
artifact as an independent approval.

### Static ELF inspection

Commit `19724225becd591a7384c85d8ca73b8b141c7ccc` adds
`tools/c2o_inspect_native.py`.

```sh
python tools/c2o_inspect_native.py /approved/artifact.so --sha256 APPROVED_SHA256
# Only for artifacts expected to carry gfx90a code objects:
python tools/c2o_inspect_native.py /approved/artifact.so --sha256 APPROVED_SHA256 --require-gfx90a
```

- Open a regular file without following its final symlink, check its
  independently approved SHA-256, inspect the same descriptor, and rehash
  it at the end. No import, dlopen, ldd or code execution from the artifact.
- GNU readelf reports direct DT_NEEDED entries, RPATH/RUNPATH, required
  symbol-version names and build IDs. Non-origin/empty search paths and
  path-valued dependencies are flagged for review, not silently approved.
  Origin-relative paths themselves also need review against actual deployment
  directory ownership and permitted library search roots.
- Inspect little-endian ELF64 AMD HSA code-object headers and supported
  uncompressed Clang offload bundle tables in recognized ELF sections.
  Require matching declared HIP target and inner ELF machine/architecture
  flags for recognized targets. The gfx90a machine value 0x3f (low eight
  e_flags bits) was checked against LLVM's ELF definitions. Recognized
  architecture mapping is limited to gfx90a/gfx942/gfx950. Compressed
  bundles, new offload formats and other architecture encodings require
  separately qualified inspection tools. A header-only fixture can satisfy
  the header parser, so this is **header evidence**, not proof of an
  executable or complete kernel set.
- The optional gfx90a gate fails if recognized coverage is absent or
  unsupported sections were encountered. It does not prove that every
  required kernel has a matching code object or that XNACK/SRAMECC
  features, code-object ABI, symbol resolution, driver or runtime versions
  agree. Resolve DT_NEEDED transitively against the actual controlled
  environment and inspect code-object metadata, exported symbols and
  per-kernel availability before native qualification.

On local Python 3.13.5 and system gcc/readelf, all 11 new tests passed.
The suite includes a compiled x86-64 shared object with DT_NEEDED and
RUNPATH checks, wrong-hash/symlink rejection, and synthetic AMD HSA
headers, offload tables, truncation and mismatch tests. Separately, the
system libz.so.1 ELF was successfully inspected (DT_NEEDED libc.so.6,
GLIBC version requirements and build ID). No actual ROCm/vLLM artifact
or GPU kernel was obtained or qualified.

### Python-wheel SBOM

Commit `356d34ea6c6f43982298cd81d6217000a4eb5188` adds
`tools/c2o_make_sbom.py`.

```sh
python tools/c2o_make_sbom.py /approved/wheels /approved/manifest.json \
    /approved/roots.json --source-commit FULL_C2O_COMMIT > python-wheels.cdx.json
```

Requires the reference Linux x86_64 CPython 3.14 environment and the
previously reviewed packaging dependency. The CLI invokes archive/RECORD
inspection and closure validation, then emits a deterministic CycloneDX
1.6 JSON wheel inventory with exact versions, PyPI package URLs, SHA-256
hashes, dependency edges (including leaf nodes), selected extras, target
markers and hashes of the input manifest/root bytes. The source commit is
a caller-declared identity. The composition is explicitly incomplete:
native, system and source components, licenses, advisory findings and
publisher/build attestations are not included. Do not label this as the
complete deployment SBOM or a vulnerability-free environment. Validate
against the official CycloneDX schema and supplement with qualified native
and system package inventory and dated vulnerability screening before
release. Eight synthetic inventory/graph tests passed locally; the real
reference-wheelhouse CLI and external schema validation are pending.

### Build output comparison and provenance record

Commit `7b307a91c3a1d95c3896855627696b56e3e64997` adds
`tools/c2o_compare_builds.py`. Supply separate immutable output
directories from two independently executed clean builds and a reviewed
JSON comparison plan with these fields:

```json
{
  "schema_version": 1,
  "source_commit": "<40 lowercase hex characters>",
  "build_input_manifest_sha256": "<64 lowercase hex characters>",
  "runtime_manifest_sha256": "<64 lowercase hex characters>",
  "recipe_sha256": "<64 lowercase hex characters>",
  "artifacts": ["expected-wheel.whl"]
}
```

```sh
python tools/c2o_compare_builds.py /build-a/dist /build-b/dist /approved/plan.json
```

The comparison validates exact flat file membership, rejects symlinks
and shared corresponding output inodes, hashes regular files and checks
for metadata changes during hashing. It records both artifact inventories,
input plan SHA-256 and differences; returns nonzero if outputs differ.
Eight offline fixture tests passed. Byte equality alone does not establish
that the builds were genuinely independent or that the declared inputs were
used. Record clean Git tree and submodule identities, compiler/linker/Python
and ROCm versions, build environment/container digest, exact commands and
logs, dependency manifest hashes, generated binaries and native inspection
results from each run. Store these in an independently authenticated
provenance record, then sign the final release artifact and SBOM with the
approved release identity. No signing key, release, attestation or native
build was created in this stage.

### Stage evidence and outstanding source review

Local combined test command over the six newly authored files:
`python -m unittest discover -s tests/c2o_offline -q`: **27 passed**.
Python compileall of these tools/tests passed; exact Git blob hashes for
all six source/test files matched the locally tested files before advancing
the branch. The earlier 120 CPU passes are historical stage evidence, not
a fresh whole-suite pass; the nine GPU cases remain pending.

Re-reviewed the current GEMM dispatch, padding helper, actual-device
eligibility and native wvSplitK launch source. Upstream's launch grid and
shape selection consume the CU count, and C2O passes the process helper's
count through to the padding/native path. The direct pad helper currently
checks positivity, not agreement with actual device properties. Further
work should verify device-specific CU selection, integer bounds of native
launch/index arithmetic, and validate the full dispatcher on mixed devices,
including native fallback, bias and misaligned offset views. This stage
does not change kernel or tuning code or assert those issues have been
closed. Existing native source references for Mamba/causal-conv1d and
optional components also require explicit gfx90a build/qualification rather
than inference from their upstream default architecture lists.

The local runtime still cannot resolve PyPI, GitHub or repo.amd.com via
DNS. Actual archive acquisition, reference dependency closure and patched
setuptools build experiments, complete SBOM, independent native builds,
advisory scan, actual GPU code-object and runtime ABI qualification remain
open. GitHub returned zero runs for the integration branch during this
stage; no remote CI success is claimed.

## 9. Native host dispatch source correction — 2026-12-13

See the integration record's "Device-specific native dispatch and eager
override" section for the three code commits and 37 new targeted CPU
regression cases. The previous 27 artifact-tool cases were rerun against
their exact committed source/test blobs and all passed.

The new Python guard applies to the candidate's gfx90a dispatch and
direct padding helper. It is not proof that arbitrary direct calls into
the upstream native ABI are safe. Conservative fallback and the C++
device-property lookup overhead must be benchmarked, and the complete
ROCm extension build and GPU tests remain required. The current
runtime preflight validates versions, paths and operator registration;
it cannot attest that the native extension was compiled from the
corrected source. Because csrc/rocm/skinny_gemms.cuh and
skinny_gemms_swmmac.cu now differ from upstream, even an exact pinned
upstream precompiled wheel cannot replace a clean candidate build.
Record and verify its native artifact hashes, compiler/toolchain
identity and complete build provenance.

The isolated offline workflow now includes native skinny-GEMM and
runner/dispatch path triggers, checks that the host tools are present,
and syntax-checks the targeted CPU tests and edited Python modules.
It still does not install or run the PyTorch-dependent suite or compile
HIP code. Actual Actions permissions and remote execution remain
unverified. Local dependency acquisition is still blocked by DNS;
the full resolved dependency closure, advisory scan, patched setuptools
experiment, complete SBOM, native builds and GPU qualification remain
open.

## 10. Direct native launch contracts and persistent tail — 2026-12-13

The integration record documents two native source corrections and the
new direct GPU test suite. Four new offline cases passed, including an
undefined-behavior-sanitized standalone geometry test and the CPU
persistent-loop model. All 23 new GPU cases collected and skipped locally.
The actual HIP translation units were not compiled. Device-dependent
geometry checks, supported row-stride and bias contracts, monotonic tail
stores and their real native numerical/performance behavior need
qualification. Run the fragmented single-workgroup case only on isolated
test hardware with an external watchdog and a recovery plan.

The build manifest must bind the exact candidate source, including
skinny_gemms_contract.h, the corrected wvSplitK/LLMM1 launchers and
skinny_gemms.cuh. The pinned upstream binary is not sufficient. The
runtime preflight alone does not establish this source-to-binary identity.
The isolated offline CI path filters include the new native header and
GPU test sources for syntax checks; actual remote runs remain unverified.
All dependency acquisition, build provenance, vulnerability/SBOM and
native runtime/performance gates previously listed remain open.

## 11. Attention scratch and split-K safety — 2026-12-13

The integration record's attention section identifies four new code/test
commits and their scoped local evidence: 47 passes and 12 GPU skips.
The corrected source includes all three Triton unified-attention producer
paths and both reduction paths, plus actual V-dimension DiffKV scratch
allocation and metadata/device checks. Compile the exact candidate's
Triton source with the pinned stack; do not infer runtime compatibility
from CPU tensor arithmetic or extracted-helper execution. Capture
compiler identity, generated code objects and launch selection for the
16/256/2D comparison, and qualify graph replay, concurrent scratch
ownership, quantized paths and long-context performance. Host metadata
check overhead and conservative fallback behavior remain unmeasured.
The offline workflow now tracks the affected attention source files and
syntax-checks them; remote CI is still unverified. Previous acquisition,
native binary provenance, advisory scan, complete SBOM and reproducible
build gates remain open; this stage did not reacquire dependency archives.

## 12. Reduction-counting GEMM and QuickReduce — 2026-12-13

See the integration record for five source/test commits and the scoped
33 new host/CPU passes. The changed native sources include the gfx950
reduction-counting launcher, shared skinny-GEMM kernel and contract,
and QuickReduce's host lifecycle, IPC layout, codec checks and direct
operator entry points. Native translation units and distributed GPU
operations have not run. The source-derived QuickReduce data allocation
bound (76 MiB at the default maximum message capacity) is not a measured
GPU result; all ranks must use the matched candidate build and compatible
configuration. The exact source-to-binary identity, ABI, code objects,
actual IPC and graph behavior, and performance remain qualification gates.
The offline workflow tracks the affected sources and test files; remote
CI execution is not established. The prior dependency, provenance,
complete SBOM, reproducible build and advisory-screening gates remain open.

## 13. Quantized skinny GEMM and SWMMAC — 2026-12-13

Four new code/test commits are identified in the integration record's
quantized GEMM section. The local evidence is 19 targeted host/CPU
passes and 16 deferred GPU cases (collected and skipped). The exact
candidate native build must include the quantized launch contract,
INT4/INT8/FP8 launchers and corrected INT4/FP8 kernel sources, in
addition to the earlier native changes. Native operator registration,
architecture code objects, GPU numerical behavior and performance
are not established by standalone C++ geometry or mocked Python
eligibility tests. The new quantized native cases require supported
CDNA3/4 or RDNA devices, not just the reference gfx90a MI250. The
isolated offline CI now tracks the added header and dispatcher sources
and checks their Python syntax; remote execution remains unverified.
Actual wheelhouse acquisition, patched build-dependency testing,
native ABI and source-to-binary provenance, complete SBOM and
advisory-screening gates remain open.

## 14. Approved native artifact identity — 2026-12-13

The candidate native preflight now requires a separately approved
manifest. The operator must first build the exact candidate, independently
inspect and verify its native files, complete the build record and record
its digest. The record should contain the clean commit/tree, dependency
and recipe digests, compiler/ROCm/PyTorch/Triton identities, build
commands/logs and artifact inspection results. Use separate clean builds
and compare outputs where feasible. The following creates a **draft**, not
an approval or verified attestation:

```sh
# From the exact clean, built candidate checkout:
python tools/c2o_native_identity.py draft \
    --provenance-sha256 "$REVIEWED_BUILD_RECORD_SHA256" \
    > /review/native.draft.json
```

Review the draft against independently verified build artifacts and source
provenance. An authorized owner/release reviewer approves the exact
manifest bytes and communicates their SHA-256 separately over a trusted
channel. Install that approved manifest in an operator-controlled location
outside the checkout. Do not derive the expected approval hash from the
local manifest at launch, or approve an inventory merely because the
draft command succeeded.

```sh
# The expected digest must come from the independent approval:
export C2O_NATIVE_MANIFEST=/approved/native.json
export C2O_NATIVE_MANIFEST_SHA256="$APPROVED_NATIVE_SHA256"
python tools/c2o_native_identity.py verify "$C2O_NATIVE_MANIFEST" \
    --sha256 "$C2O_NATIVE_MANIFEST_SHA256"
python tools/c2o_runtime_preflight.py --devices 8
# Only on the qualification host after the other gates:
MODEL=/path/to/local/model ./examples/serve-tp8-mtp2.sh
```

The version-1 manifest binds the exact Git commit and tree, reviewed
build-record SHA-256 and exact native file inventory under vllm/. The
verifier checks regular files, membership, sizes, SHA-256, Git tracked
cleanliness/index flags and required extension resolution without
importing native code. Runtime preflight additionally checks actual
loaded extension origins and operator registration. The digest of the
external build record is declarative here; the operator must separately
verify and authenticate that record. This is not a full signed
attestation or proof that a specific compiler built the observed files.
The tool assumes a trusted, immutable/quiescent checkout, interpreter,
Git configuration and runtime environment. It does not cover all
untracked Python, runtime-generated code, external dependency/system
libraries or post-check mutation. Verify those independently. No actual
reference native manifest has been approved or generated in this CPU-only
stage.

20 native identity fixture tests and four preflight integration tests
passed; all 13 previous runtime preflight tests also passed. The GQA
stage adds 53 targeted CPU cases and eight deferred GPU cases.
The exact local source/test blobs were checked; the actual ROCm build,
Triton compilation, external provenance approval, full dependency and
ABI closure, vulnerability screening and remote CI remain open.
