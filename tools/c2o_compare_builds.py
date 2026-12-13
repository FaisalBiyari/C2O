# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare two isolated build output directories by content, without executing them."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path


def digest(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Not a regular file: {path.name}")
        value = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(fd)
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError(f"File changed during hashing: {path.name}")
        return {"sha256": value, "size": info.st_size}


def inventory(directory, filenames):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Expected real build output directory")
    if set(p.name for p in directory.iterdir()) != set(filenames):
        raise ValueError("Build output membership differs from expected artifacts")
    return {name: digest(directory / name) for name in sorted(filenames)}


def compare(first, second, plan):
    if plan.get("schema_version") != 1 or not re.fullmatch(r"[0-9a-f]{40}", plan["source_commit"]):
        raise ValueError("Expected schema version 1 and exact source commit")
    for field in ("build_input_manifest_sha256", "runtime_manifest_sha256", "recipe_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", plan[field]):
            raise ValueError(f"Expected SHA-256 for {field}")
    filenames = plan["artifacts"]
    if (not isinstance(filenames, list) or not filenames or len(filenames) != len(set(filenames))
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name) for name in filenames)):
        raise ValueError("Expected unique flat artifact filenames")
    if first.samefile(second):
        raise ValueError("Build output directories must be distinct")
    a, b = inventory(first, filenames), inventory(second, filenames)
    for name in filenames:
        if (first / name).samefile(second / name):
            raise ValueError(f"Shared output inode: {name}")
    differences = [name for name in sorted(filenames) if a[name] != b[name]]
    return {"declared_inputs": plan, "first": a, "second": b, "differences": differences,
            "byte_identical": not differences,
            "scope": "unsigned output comparison; does not prove clean independent builds, input provenance or ABI"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        raw = args.plan.read_bytes()
        report = compare(args.first, args.second, json.loads(raw))
        report["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        print(f"Build comparison failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["byte_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
