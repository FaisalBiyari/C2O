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
# For hardware qualification only, after successful native preflight:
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
