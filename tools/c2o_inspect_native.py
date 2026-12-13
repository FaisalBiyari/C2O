# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static inspection of approved Linux ELF artifacts; never load them."""

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
from pathlib import Path

BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
AMDGPU = 224
ARCHES = {0x3f: "gfx90a", 0x4c: "gfx942", 0x4f: "gfx950"}


def elf_header(data, offset=0, end=None):
    end = len(data) if end is None else end
    if offset < 0 or end - offset < 64 or end > len(data):
        raise ValueError("Truncated ELF header")
    if data[offset:offset + 6] != b"\x7fELF\x02\x01" or data[offset + 6] != 1:
        raise ValueError("Expected little-endian ELF64 version 1")
    fields = struct.unpack_from("<HHIQQQIHHHHHH", data, offset + 16)
    if fields[2] != 1 or fields[7] != 64:
        raise ValueError("Invalid ELF version or header size")
    return {"type": fields[0], "machine": fields[1], "flags": fields[6],
            "section_offset": fields[5], "section_size": fields[10],
            "section_count": fields[11], "string_index": fields[12],
            "osabi": data[offset + 7], "abi_version": data[offset + 8]}


def sections(data, header):
    offset, size, count, strings = (header[key] for key in
        ("section_offset", "section_size", "section_count", "string_index"))
    if size != 64 or not count or strings >= count or offset + size * count > len(data):
        raise ValueError("Unsupported or invalid ELF section table")
    rows = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * size) for i in range(count)]
    names = rows[strings]
    if names[1] != 3 or names[4] + names[5] > len(data):
        raise ValueError("Invalid ELF section-name table")
    for row in rows:
        if row[0] >= names[5]:
            raise ValueError("Invalid ELF section name")
        pos = names[4] + row[0]
        end = data.find(b"\0", pos, names[4] + names[5])
        if end < 0:
            raise ValueError("Unterminated ELF section name")
        name = data[pos:end].decode("ascii", errors="replace")
        if row[1] != 8 and row[4] + row[5] > len(data):
            raise ValueError(f"Truncated ELF section: {name}")
        yield name, row[4], row[5]


def code_object(data, offset, end):
    h = elf_header(data, offset, end)
    if h["machine"] != AMDGPU or h["osabi"] != 64 or h["type"] != 3:
        raise ValueError("Expected AMD HSA ELF shared code object")
    # HSA v3+ encodes architecture in the low eight e_flags bits.
    if h["abi_version"] not in (1, 2, 3, 4):
        raise ValueError("Unsupported AMD HSA code-object ABI version")
    mach = h["flags"] & 0xff
    return {"arch": ARCHES.get(mach, f"unknown-0x{mach:02x}"),
            "flags": f"0x{h['flags']:x}", "abi_version": h["abi_version"]}


def parse_bundle(data, start, end):
    """Read the uncompressed Clang offload bundle table and inner ELF headers."""
    pos = start + len(BUNDLE)
    if end - pos < 8:
        raise ValueError("Truncated bundle count")
    count, = struct.unpack_from("<Q", data, pos)
    pos += 8
    if not 0 < count <= 4096:
        raise ValueError("Unsupported offload bundle count")
    entries = []
    for _ in range(count):
        if end - pos < 24:
            raise ValueError("Truncated offload bundle descriptor")
        offset, size, length = struct.unpack_from("<QQQ", data, pos)
        pos += 24
        if not 0 < length <= 4096 or pos + length > end:
            raise ValueError("Invalid offload target identifier")
        target = data[pos:pos + length].decode("ascii")
        pos += length
        if start + offset + size > end:
            raise ValueError("Offload bundle exceeds section")
        entries.append((start + offset, size, target))
    result = []
    previous = pos
    for offset, size, target in sorted(entries):
        if offset < previous:
            raise ValueError("Overlapping offload bundle entries")
        previous = offset + size
        if target.startswith("hip-") or target.startswith("hipv4-"):
            if "amdgcn-amd-amdhsa" not in target:
                raise ValueError("Unsupported HIP target triple")
            code = code_object(data, offset, offset + size)
            declared = re.search(r"(?:^|-)gfx([0-9a-f]+)(?=:|$)", target)
            if not declared or code["arch"] != "gfx" + declared[1]:
                raise ValueError("Bundle target and inner ELF architecture disagree")
            result.append({**code, "target": target})
    return result, previous


def inspect_code_objects(data):
    h = elf_header(data)
    if h["machine"] == AMDGPU:
        return [code_object(data, 0, len(data))], []
    if h["machine"] != 62:
        raise ValueError("Expected x86-64 host ELF or AMDGPU code object")
    found, unsupported = [], []
    for name, start, size in sections(data, h):
        if name not in (".hip_fatbin", ".llvm.offloading", ".hipFatBinSegment") or not size:
            continue
        # .hipFatBinSegment usually holds host registration records, not images.
        if name == ".hipFatBinSegment":
            continue
        end = start + size
        pos = start
        while pos < end:
            if data[pos:pos + 1] == b"\0":
                pos += 1
                continue
            if data[pos:pos + len(BUNDLE)] != BUNDLE:
                unsupported.append(name)
                break
            objects, next_pos = parse_bundle(data, pos, end)
            found.extend(objects)
            if next_pos <= pos:
                raise ValueError("Invalid offload bundle extent")
            pos = next_pos
    return found, sorted(set(unsupported))


def dynamic_metadata(output):
    needed = re.findall(r"\(NEEDED\).*?\[([^\]\n]+)\]", output)
    paths = re.findall(r"\((?:RPATH|RUNPATH)\).*?\[([^\]\n]*)\]", output)
    versions = set()
    in_needs = False
    for line in output.splitlines():
        if line.startswith("Version "):
            in_needs = line.startswith("Version needs section")
        if in_needs:
            versions.update(re.findall(r"\bName: (\S+)", line))
    flags = []
    for name in needed:
        if "/" in name or "\\" in name:
            flags.append(f"path-valued DT_NEEDED: {name}")
    for path in paths:
        for entry in path.split(":"):
            if not entry.startswith(("$ORIGIN/", "${ORIGIN}/")) and entry not in ("$ORIGIN", "${ORIGIN}"):
                flags.append(f"non-origin or empty search path: {entry!r}")
    return {"needed": sorted(set(needed)), "search_paths": paths,
            "required_symbol_versions": sorted(versions), "review_flags": flags,
            "build_ids": re.findall(r"Build ID: ([0-9a-fA-F]+)", output)}


def inspect(path, expected_sha, require_gfx90a=False):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha):
        raise ValueError("Expected approved SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected regular ELF file")
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha:
            raise ValueError("Approved ELF SHA-256 mismatch")
        if os.fstat(fd).st_size < 64:
            raise ValueError("Truncated ELF file")
        with mmap.mmap(fd, 0, access=mmap.ACCESS_READ) as data:
            h = elf_header(data)
            objects, unsupported = inspect_code_objects(data)
        readelf = shutil.which("readelf", path="/usr/bin:/bin")
        if readelf is None:
            raise ValueError("System readelf is required")
        # Inspect the already opened descriptor, never run ldd or import the ELF.
        completed = subprocess.run([readelf, "-W", "-d", "-V", "-n", f"/proc/self/fd/{fd}"],
            pass_fds=(fd,), capture_output=True, text=True, timeout=120,
            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"}, check=True)
        if completed.stderr.strip():
            raise ValueError("readelf reported diagnostics: " + completed.stderr.strip())
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha:
            raise ValueError("ELF changed during inspection")
    metadata = dynamic_metadata(completed.stdout)
    if require_gfx90a and (unsupported or not any(c["arch"] == "gfx90a" for c in objects)):
        raise ValueError("gfx90a header coverage not established in supported offload format")
    return {"sha256": expected_sha, "machine": h["machine"], "elf_type": h["type"],
            "code_object_headers": objects, "unsupported_offload_sections": unsupported,
            **metadata, "scope": "static metadata/header inspection only; not runtime linkage or GPU ABI qualification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--require-gfx90a", action="store_true")
    args = parser.parse_args()
    try:
        result = inspect(args.artifact, args.sha256, args.require_gfx90a)
    except (ValueError, OSError, subprocess.SubprocessError, struct.error) as exc:
        print(f"Native inspection failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
