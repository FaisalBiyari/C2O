#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify an independently approved wheel manifest without importing wheels."""

import argparse
import hashlib
import json
import re
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

MAX_METADATA = 8 * 1024 * 1024


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(wheelhouse, manifest):
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("wheels"), list):
        raise ValueError("Expected schema_version 1 and a wheels list")
    entries = manifest["wheels"]
    if not entries:
        raise ValueError("Empty wheel manifest")
    expected = set()
    packages = set()
    for item in entries:
        filename = item["filename"]
        name = item["name"]
        version = item["version"]
        digest = item["sha256"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", filename)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", version)
        ):
            raise ValueError("Invalid wheel identity or SHA-256")
        source = urlsplit(item["source"])
        if source.scheme != "https" or not source.hostname or source.username or source.password or source.fragment:
            raise ValueError("Wheel source must be a credential-free HTTPS URL")
        package = canonical(name)
        if filename in expected or package in packages:
            raise ValueError("Duplicate wheel filename or package")
        expected.add(filename)
        packages.add(package)
    if not wheelhouse.is_dir() or wheelhouse.is_symlink():
        raise ValueError("Expected a real wheelhouse directory")
    actual = {path.name for path in wheelhouse.iterdir()}
    if actual != expected:
        raise ValueError(f"Wheelhouse differs from manifest: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    results = []
    for item in sorted(entries, key=lambda row: row["filename"]):
        filename = item["filename"]
        path = wheelhouse / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Not a regular wheel file: {filename}")
        if sha256(path) != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        # Wheel filenames contain 5 fields or 6 with a build tag. The
        # distribution and version fields cannot themselves contain hyphens.
        fields = filename[:-4].split("-")
        if len(fields) not in (5, 6) or canonical(fields[0]) != canonical(item["name"]) or fields[1] != item["version"]:
            raise ValueError(f"Wheel filename identity mismatch: {filename}")
        dist_info = "-".join(fields[:2]) + ".dist-info/"
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate ZIP members: {filename}")
            for member in names:
                components = PurePosixPath(member).parts
                if not components or member.startswith("/") or "\\" in member or ".." in components:
                    raise ValueError(f"Unsafe ZIP member: {filename}")
            if [n for n in names if n.endswith(".dist-info/METADATA")] != [dist_info + "METADATA"]:
                raise ValueError(f"Unexpected METADATA location: {filename}")
            for required in ("METADATA", "WHEEL", "RECORD"):
                if dist_info + required not in names:
                    raise ValueError(f"Missing {required}: {filename}")
            info = archive.getinfo(dist_info + "METADATA")
            if info.file_size > MAX_METADATA:
                raise ValueError(f"Oversized METADATA: {filename}")
            metadata = BytesParser().parsebytes(archive.read(info))
            if (
                len(metadata.get_all("Name", [])) != 1
                or len(metadata.get_all("Version", [])) != 1
                or canonical(metadata["Name"]) != canonical(item["name"])
                or metadata["Version"] != item["version"]
            ):
                raise ValueError(f"METADATA identity mismatch: {filename}")
            results.append({
                "filename": filename, "name": metadata["Name"],
                "version": metadata["Version"], "sha256": item["sha256"],
                "requires_python": metadata.get("Requires-Python"),
                "requires_dist": metadata.get_all("Requires-Dist", []),
                "source": item["source"],
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = verify(args.wheelhouse, manifest)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile) as exc:
        print(f"Wheel verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"verified": result, "scope": "approved SHA-256 and wheel metadata identity only; not closure, tags, RECORD or vulnerability qualification"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
