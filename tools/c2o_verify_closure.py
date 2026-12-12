# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate an approved wheel-only dependency closure on its target interpreter."""

import argparse
import json
import sys
import zipfile
from collections import deque
from email.parser import BytesParser
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def applies(requirement, environment, extras):
    return requirement.marker is None or any(
        requirement.marker.evaluate(environment={**environment, "extra": extra}, context="metadata")
        for extra in ("", *sorted(extras))
    )


def validate_closure(wheels, roots, environment, compatible_tags):
    """Check metadata and reachability, including extras activated transitively."""
    if not isinstance(roots, list) or not roots or not all(isinstance(r, str) for r in roots):
        raise ValueError("roots must be a nonempty list of requirement strings")
    available = {}
    for item in wheels:
        name = canonicalize_name(item["name"])
        if name in available:
            raise ValueError(f"Duplicate distribution: {name}")
        filename_name, version, _, tags = parse_wheel_filename(item["filename"])
        if filename_name != name or version != Version(item["version"]):
            raise ValueError(f"Filename identity mismatch: {name}")
        declared_tags = set().union(*(parse_tag(tag) for tag in item["wheel_tags"]))
        if tags != declared_tags:
            raise ValueError(f"WHEEL tag mismatch: {name}")
        if not tags.intersection(compatible_tags):
            raise ValueError(f"Incompatible wheel tags: {name}")
        if item.get("requires_python") and not SpecifierSet(item["requires_python"]).contains(environment["python_full_version"], prereleases=True):
            raise ValueError(f"Incompatible Requires-Python: {name}")
        extras = [canonicalize_name(extra, validate=True) for extra in item["provides_extra"]]
        if len(extras) != len(set(extras)):
            raise ValueError(f"Duplicate Provides-Extra: {name}")
        available[name] = (version, set(extras), [Requirement(r) for r in item["requires_dist"]])
    queue = deque(("<root>", Requirement(root)) for root in roots)
    active = {}
    edges = set()
    while queue:
        parent, req = queue.popleft()
        if not applies(req, environment, active.get(parent, set())):
            continue
        name = canonicalize_name(req.name)
        if req.url:
            raise ValueError(f"Direct URL requirement is not permitted: {parent} -> {name}")
        if name not in available:
            raise ValueError(f"Missing dependency: {parent} -> {name}")
        version, provided, dependencies = available[name]
        if not req.specifier.contains(version, prereleases=True):
            raise ValueError(f"Unsatisfied version: {parent} -> {req}, found {version}")
        requested = {canonicalize_name(extra) for extra in req.extras}
        if not requested <= provided:
            raise ValueError(f"Unknown extra: {name}: {sorted(requested - provided)}")
        edges.add((parent, name, str(req)))
        if name not in active or not requested <= active[name]:
            active.setdefault(name, set()).update(requested)
            queue.extend((name, child) for child in dependencies)
    if not active:
        raise ValueError("No active root requirements")
    if set(available) != set(active):
        raise ValueError(f"Unreachable wheels: {sorted(set(available) - set(active))}")
    return {"packages": {name: {"version": str(available[name][0]), "extras": sorted(extras)} for name, extras in sorted(active.items())}, "edges": sorted(edges)}


def read_metadata(wheelhouse, manifest):
    from c2o_verify_records import audit_archive
    from c2o_verify_wheelhouse import verify

    wheels = verify(wheelhouse, manifest)
    for item in wheels:
        path = wheelhouse / item["filename"]
        item["record"] = audit_archive(path, item["sha256"])
        dist_info = "-".join(item["filename"].split("-")[:2]) + ".dist-info/"
        with zipfile.ZipFile(path) as archive:
            metadata = BytesParser().parsebytes(archive.read(dist_info + "METADATA"))
            wheel_info = archive.getinfo(dist_info + "WHEEL")
            if wheel_info.file_size > 1024 * 1024:
                raise ValueError("Oversized WHEEL metadata")
            wheel = BytesParser().parsebytes(archive.read(wheel_info))
            if len(metadata.get_all("Requires-Python", [])) > 1:
                raise ValueError("Duplicate Requires-Python")
            if wheel.get_all("Wheel-Version", []) != ["1.0"]:
                raise ValueError("Unsupported or ambiguous Wheel-Version")
            item["provides_extra"] = metadata.get_all("Provides-Extra", [])
            item["wheel_tags"] = wheel.get_all("Tag", [])
    return wheels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("roots", type=Path, help="independently approved JSON list of root requirements")
    args = parser.parse_args()
    env = default_environment()
    if (env["implementation_name"], env["python_version"], env["sys_platform"], env["platform_machine"]) != ("cpython", "3.14", "linux", "x86_64"):
        parser.error("Run on the reference Linux x86_64 CPython 3.14 target; no host-tag substitution")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        roots = json.loads(args.roots.read_text(encoding="utf-8"))
        wheels = read_metadata(args.wheelhouse, manifest)
        result = validate_closure(wheels, roots, env, set(sys_tags()))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"Closure verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"target": env, "closure": result, "scope": "wheel metadata closure only; not advisory, provenance, native ABI or installation approval"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
