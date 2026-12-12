# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audit wheel RECORD contents without extraction or package execution."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import zipfile
from pathlib import Path

HASHES = {"sha256", "sha384", "sha512"}
MAX_RECORD = 64 * 1024 * 1024
CHUNK = 1024 * 1024


def _path(name):
    if not name or "\\" in name or "\x00" in name:
        raise ValueError(f"Unsafe wheel path: {name!r}")
    parts = name.removesuffix("/").split("/")
    if any(p in ("", ".", "..") for p in parts) or ":" in parts[0]:
        raise ValueError(f"Unsafe wheel path: {name!r}")
    return "/".join(parts)


def audit_archive(path, expected_sha256):
    """Recheck approved archive hash and every RECORD member on one descriptor."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Invalid approved SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise ValueError("Wheel is not a regular file")
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Approved archive SHA-256 mismatch")
        source.seek(0)
        with zipfile.ZipFile(source) as archive:
            members = {}
            directories = set()
            for info in archive.infolist():
                name = _path(info.orig_filename)
                if name in members or name in directories:
                    raise ValueError(f"Duplicate wheel path: {name}")
                mode = stat.S_IFMT(info.external_attr >> 16) if info.create_system == 3 else 0
                if info.is_dir():
                    if mode not in (0, stat.S_IFDIR) or info.file_size:
                        raise ValueError(f"Invalid directory member: {name}")
                    directories.add(name)
                else:
                    if mode not in (0, stat.S_IFREG) or info.flag_bits & 1:
                        raise ValueError(f"Unsupported special/encrypted member: {name}")
                    members[name] = info
            for name in members.keys() | directories:
                parts = name.split("/")
                if any("/".join(parts[:i]) in members for i in range(1, len(parts))):
                    raise ValueError(f"File/directory collision: {name}")
            records = [n for n in members if n.endswith(".dist-info/RECORD")]
            if len(records) != 1 or records[0].count("/") != 1:
                raise ValueError("Expected exactly one top-level RECORD")
            record = records[0]
            if any(record + suffix in members for suffix in (".jws", ".p7s")):
                raise ValueError("Legacy RECORD signature members are not supported")
            if members[record].file_size > MAX_RECORD:
                raise ValueError("Oversized RECORD")
            rows = csv.reader(io.StringIO(archive.read(members[record]).decode("utf-8"), newline=""), strict=True)
            seen = set()
            total = 0
            for row in rows:
                if len(row) != 3:
                    raise ValueError("Invalid RECORD row")
                name, digest, size = row
                if _path(name) != name or name in seen or name not in members:
                    raise ValueError(f"Unexpected/duplicate RECORD member: {name}")
                seen.add(name)
                if name == record:
                    if digest or size:
                        raise ValueError("RECORD must not hash itself")
                    continue
                alg, sep, encoded = digest.partition("=")
                if sep != "=" or alg not in HASHES or not re.fullmatch(r"[A-Za-z0-9_-]+", encoded):
                    raise ValueError(f"Unsupported/missing RECORD digest: {name}")
                info = members[name]
                if not re.fullmatch(r"0|[1-9][0-9]*", size) or int(size) != info.file_size:
                    raise ValueError(f"RECORD size mismatch: {name}")
                actual = hashlib.new(alg)
                count = 0
                with archive.open(info) as stream:
                    for chunk in iter(lambda: stream.read(CHUNK), b""):
                        actual.update(chunk)
                        count += len(chunk)
                        if count > info.file_size:
                            raise ValueError(f"Oversized decompressed member: {name}")
                if count != info.file_size or base64.urlsafe_b64encode(actual.digest()).decode().rstrip("=") != encoded:
                    raise ValueError(f"RECORD hash mismatch: {name}")
                total += count
            if seen != set(members):
                raise ValueError(f"RECORD missing members: {sorted(set(members) - seen)}")
            return {"members": len(seen), "verified_bytes": total}


def main():
    from c2o_verify_wheelhouse import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        results = verify(args.wheelhouse, manifest)
        for item in results:
            item["record"] = audit_archive(args.wheelhouse / item["filename"], item["sha256"])
    except (ValueError, KeyError, TypeError, AttributeError, OSError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"Wheel RECORD verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"verified": results, "scope": "approved archive hashes, metadata and RECORD only; not target compatibility or security approval"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
