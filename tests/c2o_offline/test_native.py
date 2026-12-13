# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic offload headers plus a real, locally compiled x86-64 ELF."""

import hashlib
import importlib.util
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "native", Path(__file__).resolve().parents[2] / "tools/c2o_inspect_native.py"
)
assert SPEC is not None and SPEC.loader is not None
native = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native)


def header(machine=62, flags=0, osabi=0, abi=0, sections=0, count=0, strings=0):
    ident = b"\x7fELF\x02\x01\x01" + bytes([osabi, abi]) + bytes(7)
    return ident + struct.pack("<HHIQQQIHHHHHH", 3, machine, 1, 0, 0,
                               sections, flags, 64, 0, 0, 64, count, strings)


def device(flags=0x3f, abi=3):
    return header(machine=224, flags=flags, osabi=64, abi=abi)


def bundle(target=b"hipv4-amdgcn-amd-amdhsa--gfx90a:sramecc+:xnack-", payload=None):
    payload = device() if payload is None else payload
    offset = len(native.BUNDLE) + 8 + 24 + len(target)
    return native.BUNDLE + struct.pack("<QQQQ", 1, offset, len(payload), len(target)) + target + payload


def host(payload):
    names = b"\0.shstrtab\0.hip_fatbin\0"
    start = 64 + len(names)
    table = start + len(payload)
    sh = lambda name, kind, offset, size: struct.pack("<IIQQQQIIQQ", name, kind, 0, 0, offset, size, 0, 0, 1, 0)
    return (header(sections=table, count=3, strings=1) + names + payload +
            bytes(64) + sh(1, 3, 64, len(names)) + sh(11, 1, start, len(payload)))


class NativeTests(unittest.TestCase):
    def test_standalone_code_object_header(self):
        objects, unsupported = native.inspect_code_objects(device(0x53f))
        self.assertEqual(objects[0]["arch"], "gfx90a")
        self.assertEqual(objects[0]["flags"], "0x53f")
        self.assertEqual(unsupported, [])

    def test_host_embedded_code_object(self):
        objects, unsupported = native.inspect_code_objects(host(bundle()))
        self.assertEqual([c["arch"] for c in objects], ["gfx90a"])
        self.assertEqual(unsupported, [])

    def test_multiple_bundles_and_padding(self):
        objects, unsupported = native.inspect_code_objects(host(bundle() + bytes(8) + bundle()))
        self.assertEqual(len(objects), 2)
        self.assertEqual(unsupported, [])

    def test_architecture_mismatch(self):
        with self.assertRaisesRegex(ValueError, "architecture disagree"):
            native.inspect_code_objects(host(bundle(payload=device(0x4c))))

    def test_wrong_machine(self):
        with self.assertRaisesRegex(ValueError, "AMD HSA"):
            native.inspect_code_objects(host(bundle(payload=header())))

    def test_wrong_code_object_abi(self):
        with self.assertRaisesRegex(ValueError, "ABI version"):
            native.inspect_code_objects(device(abi=0))

    def test_strings_are_not_code_objects(self):
        objects, unsupported = native.inspect_code_objects(host(b"fake gfx90a string"))
        self.assertEqual(objects, [])
        self.assertEqual(unsupported, [".hip_fatbin"])

    def test_truncated_bundle(self):
        with self.assertRaisesRegex(ValueError, "exceeds section"):
            native.inspect_code_objects(host(bundle()[:-1]))

    def test_bad_section_table(self):
        with self.assertRaisesRegex(ValueError, "section table"):
            native.inspect_code_objects(header(sections=1000, count=3, strings=1))

    def test_dynamic_metadata_review_flags(self):
        output = """ (NEEDED) Shared library: [libtorch.so]
 (NEEDED) Shared library: [/tmp/unsafe.so]
 (RUNPATH) Library runpath: [$ORIGIN:/tmp:]
Version definition section '.gnu.version_d' contains 1 entry:
 Name: NOT_NEEDED
Version needs section '.gnu.version_r' contains 1 entry:
 Name: GLIBC_2.34
 Build ID: 1234abcd
"""
        result = native.dynamic_metadata(output)
        self.assertEqual(result["required_symbol_versions"], ["GLIBC_2.34"])
        self.assertEqual(len(result["review_flags"]), 3)
        self.assertEqual(result["build_ids"], ["1234abcd"])

    @unittest.skipUnless(shutil.which("gcc") and shutil.which("readelf"), "requires local gcc/readelf")
    def test_real_host_elf_and_fail_closed_gpu_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            code, elf = root / "test.c", root / "test.so"
            code.write_text('#include <stdio.h>\nint test(void) { return puts("test"); }\n')
            subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-rpath,$ORIGIN", "-o", str(elf), str(code)], check=True)
            digest = hashlib.sha256(elf.read_bytes()).hexdigest()
            result = native.inspect(elf, digest)
            self.assertEqual(result["machine"], 62)
            self.assertIn("libc.so.6", result["needed"])
            self.assertEqual(result["search_paths"], ["$ORIGIN"])
            with self.assertRaisesRegex(ValueError, "gfx90a header coverage"):
                native.inspect(elf, digest, True)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                native.inspect(elf, "0" * 64)
            symlink = root / "link.so"
            symlink.symlink_to(elf)
            with self.assertRaises(OSError):
                native.inspect(symlink, digest)


if __name__ == "__main__":
    unittest.main()
