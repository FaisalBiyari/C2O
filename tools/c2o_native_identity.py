#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify approved native artifact bytes in a trusted, quiescent checkout.

A draft inventory is not approval or proof of source-to-binary provenance.
The verifier requires a manifest digest supplied through a separate trust path.
"""

import argparse
import hashlib
import importlib.machinery
import json
import os
import re
import stat
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch", "vllm._rocm_C")
FIELDS = {"schema_version", "source_commit", "source_tree",
          "build_provenance_sha256", "artifacts"}


def require_hex(value, length, label):
    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", value):
        raise ValueError(f"Invalid {label}: expected {length} lowercase hex digits")


def signature(s):
    return (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def open_regular(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Not a regular file: {path}")
        return os.fdopen(fd, "rb"), info
    except BaseException:
        os.close(fd)
        raise


def verify_unchanged(path, stream, before):
    if signature(before) != signature(os.fstat(stream.fileno())) or (
        signature(before) != signature(path.lstat())
    ):
        raise ValueError(f"File changed during verification: {path}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def read_manifest(path, approved_sha256):
    require_hex(approved_sha256, 64, "approved manifest digest")
    stream, before = open_regular(path)
    with stream:
        raw = stream.read(1024 * 1024 + 1)
        verify_unchanged(path, stream, before)
    if len(raw) > 1024 * 1024:
        raise ValueError("Manifest exceeds 1 MiB")
    if hashlib.sha256(raw).hexdigest() != approved_sha256:
        raise ValueError("Approved manifest SHA-256 mismatch")
    value = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(value, dict) or set(value) != FIELDS or (
        type(value["schema_version"]) is not int or value["schema_version"] != 1
    ):
        raise ValueError("Unsupported native identity manifest schema")
    for key, length in (("source_commit", 40), ("source_tree", 40),
                        ("build_provenance_sha256", 64)):
        require_hex(value[key], length, key)
    artifacts = value["artifacts"]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Manifest has no native artifacts")
    for name, record in artifacts.items():
        rel = PurePosixPath(name)
        if (rel.is_absolute() or rel.as_posix() != name or ".." in rel.parts
                or len(rel.parts) < 2 or rel.parts[0] != "vllm" or "\\" in name):
            raise ValueError(f"Invalid native artifact path: {name}")
        if (not isinstance(record, dict) or set(record) != {"size", "sha256"}
                or type(record["size"]) is not int or record["size"] <= 0):
            raise ValueError(f"Invalid native artifact record: {name}")
        require_hex(record["sha256"], 64, f"artifact SHA-256 ({name})")
    return value


def git_identity(root):
    # Do not let inherited Git selectors redirect identity/status to a sibling.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), "-c", "core.fsmonitor=false",
             "-c", "core.untrackedCache=false", *args], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60,
        ).stdout

    if Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve() != root:
        raise ValueError("Expected the exact candidate checkout root")
    commit = git("rev-parse", "HEAD").decode("ascii").strip()
    tree = git("rev-parse", "HEAD^{tree}").decode("ascii").strip()
    require_hex(commit, 40, "Git commit")
    require_hex(tree, 40, "Git tree")
    flags = git("ls-files", "-v", "-z").split(b"\0")
    if any(entry[:1].islower() or entry.startswith(b"S ") for entry in flags):
        raise ValueError("Checkout has assume-unchanged or skip-worktree entries")
    if git("status", "--porcelain=v1", "-z", "--untracked-files=no", "--ignore-submodules=none"):
        raise ValueError("Candidate tracked checkout is dirty")
    return commit, tree


def native_inventory(root):
    package = root / "vllm"
    if not package.is_dir() or package.is_symlink():
        raise ValueError("Expected a real vllm package directory")
    records = {}

    def walk_error(exc):
        raise exc

    for directory, dirs, files in os.walk(package, followlinks=False, onerror=walk_error):
        dirs.sort()
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise ValueError(f"Symlink in native package tree: {name}")
        for name in sorted(files):
            path = Path(directory) / name
            stream, before = open_regular(path)
            with stream:
                magic = stream.read(4)
                # Include extension/shared-library names, code-object names,
                # and ELF executables without a conventional file suffix.
                native = (magic == b"\x7fELF" or ".so." in name
                          or path.suffix in (".so", ".hsaco", ".co", ".cubin"))
                if native:
                    if before.st_size <= 0:
                        raise ValueError(f"Empty native artifact: {path}")
                    stream.seek(0)
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    records[path.relative_to(root).as_posix()] = {
                        "size": before.st_size, "sha256": digest,
                    }
                verify_unchanged(path, stream, before)
    return records


def required_origins(root, records):
    origins = {}
    for name in REQUIRED:
        spec = importlib.machinery.PathFinder.find_spec(name, [str(root / "vllm")])
        if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
            raise ValueError(f"Required native extension is absent: {name}")
        path = Path(spec.origin)
        rel = path.relative_to(root).as_posix()
        if rel not in records:
            raise ValueError(f"Unapproved native extension resolution: {name}")
        origins[name] = str(path)
    return origins


def draft_manifest(root, provenance_sha256):
    require_hex(provenance_sha256, 64, "build provenance digest")
    root = Path(root).resolve()
    commit, tree = git_identity(root)
    records = native_inventory(root)
    required_origins(root, records)
    return {"schema_version": 1, "source_commit": commit, "source_tree": tree,
            "build_provenance_sha256": provenance_sha256, "artifacts": records}


def verify_identity(root, manifest_path, approved_sha256):
    if not manifest_path or not approved_sha256:
        raise ValueError("C2O_NATIVE_MANIFEST and C2O_NATIVE_MANIFEST_SHA256 are required")
    root = Path(root).resolve()
    manifest = read_manifest(Path(manifest_path), approved_sha256)
    commit, tree = git_identity(root)
    if (commit, tree) != (manifest["source_commit"], manifest["source_tree"]):
        raise ValueError("Candidate Git commit/tree differs from approved manifest")
    observed = native_inventory(root)
    expected = manifest["artifacts"]
    if observed.keys() != expected.keys():
        raise ValueError(f"Native inventory mismatch: missing={sorted(expected.keys() - observed.keys())}, "
                         f"unexpected={sorted(observed.keys() - expected.keys())}")
    for name, record in expected.items():
        if observed[name] != record:
            raise ValueError(f"Native artifact size/SHA-256 mismatch: {name}")
    origins = required_origins(root, observed)
    return {"manifest_sha256": approved_sha256, "source_commit": commit,
            "source_tree": tree, "build_provenance_sha256": manifest["build_provenance_sha256"],
            "artifacts": observed, "required_origins": origins,
            "scope": "approved byte identity only; external provenance review required"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    draft = sub.add_parser("draft", help="generate unapproved inventory")
    draft.add_argument("--provenance-sha256", required=True)
    verify = sub.add_parser("verify", help="check separately approved manifest")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        report = (draft_manifest(ROOT, args.provenance_sha256) if args.action == "draft"
                  else verify_identity(ROOT, args.manifest, args.sha256))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Native identity check failed: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
