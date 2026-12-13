# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Emit an incomplete CycloneDX Python-wheel inventory from a verified closure."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT_REF = "c2o:python-wheel-scope"


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def build_bom(wheels, closure, *, commit, manifest_hash, roots_hash, target):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected full Git commit ID")
    manifest_hash, roots_hash = sha(manifest_hash), sha(roots_hash)
    packages = closure["packages"]
    components, refs = [], {}
    for item in sorted(wheels, key=lambda w: canonical(w["name"])):
        name = canonical(item["name"])
        if name in refs or name not in packages or packages[name]["version"] != item["version"]:
            raise ValueError(f"Wheel/closure identity mismatch: {name}")
        digest = sha(item["sha256"])
        if not item["record"]["members"]:
            raise ValueError(f"Missing RECORD evidence: {name}")
        purl = f"pkg:pypi/{quote(name, safe='-')}@{quote(item['version'], safe='.-_')}"
        refs[name] = purl
        components.append({
            "type": "library", "bom-ref": purl, "name": name,
            "version": item["version"], "purl": purl,
            "hashes": [{"alg": "SHA-256", "content": digest}],
            "properties": [
                {"name": "c2o:wheel:filename", "value": item["filename"]},
                {"name": "c2o:wheel:record-members", "value": str(item["record"]["members"])},
                {"name": "c2o:wheel:selected-extras", "value": ",".join(packages[name]["extras"])},
            ],
        })
    if not refs or set(refs) != set(packages):
        raise ValueError("Wheel inventory differs from validated closure")
    graph = {ref: set() for ref in [ROOT_REF, *refs.values()]}
    for parent, child, _ in closure["edges"]:
        if child not in refs or (parent != "<root>" and parent not in refs):
            raise ValueError("Dependency references missing package")
        graph[ROOT_REF if parent == "<root>" else refs[parent]].add(refs[child])
    if not graph[ROOT_REF]:
        raise ValueError("No root dependencies")
    visited, pending = set(), [ROOT_REF]
    while pending:
        ref = pending.pop()
        if ref not in visited:
            visited.add(ref)
            pending.extend(graph[ref] - visited)
    if visited != set(graph):
        raise ValueError("Unreachable inventory component")
    properties = {
        "c2o:scope": "selected Python wheel archives only; excludes native/system/source components and vulnerabilities",
        "c2o:declared-source-commit": commit,
        "c2o:manifest-sha256": manifest_hash,
        "c2o:roots-sha256": roots_hash,
        "c2o:target-markers": json.dumps(target, sort_keys=True, separators=(",", ":")),
        "c2o:provenance": "unsigned observation; not a build or publisher attestation",
    }
    return {
        "$schema": "https://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "metadata": {
            "component": {"type": "application", "bom-ref": ROOT_REF,
                          "name": "C2O selected Python wheel scope", "version": commit},
            "properties": [{"name": k, "value": v} for k, v in sorted(properties.items())],
        },
        "components": components,
        "dependencies": [{"ref": ref, "dependsOn": sorted(children)} for ref, children in sorted(graph.items())],
        "compositions": [{"aggregate": "incomplete", "assemblies": [ROOT_REF], "dependencies": [ROOT_REF]}],
    }


def main():
    from packaging.markers import default_environment
    from packaging.tags import sys_tags
    from c2o_verify_closure import read_metadata, validate_closure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("roots", type=Path)
    parser.add_argument("--source-commit", required=True, help="declared source commit, not independently verified")
    args = parser.parse_args()
    target = default_environment()
    if (target["implementation_name"], target["python_version"], target["sys_platform"], target["platform_machine"]) != ("cpython", "3.14", "linux", "x86_64"):
        parser.error("Run on the Linux x86_64 CPython 3.14 reference interpreter")
    try:
        manifest_bytes, roots_bytes = args.manifest.read_bytes(), args.roots.read_bytes()
        wheels = read_metadata(args.wheelhouse, json.loads(manifest_bytes))
        closure = validate_closure(wheels, json.loads(roots_bytes), target, set(sys_tags()))
        bom = build_bom(wheels, closure, commit=args.source_commit,
                        manifest_hash=hashlib.sha256(manifest_bytes).hexdigest(),
                        roots_hash=hashlib.sha256(roots_bytes).hexdigest(), target=target)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(f"SBOM generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(bom, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
