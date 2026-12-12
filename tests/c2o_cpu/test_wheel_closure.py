# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic metadata tests for the explicit target closure checker."""

import importlib.util
from pathlib import Path

import pytest
from packaging.markers import default_environment
from packaging.tags import Tag

SPEC = importlib.util.spec_from_file_location(
    "closure", Path(__file__).resolve().parents[2] / "tools/c2o_verify_closure.py"
)
assert SPEC is not None and SPEC.loader is not None
closure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(closure)
ENV = {**default_environment(), "python_version": "3.14", "python_full_version": "3.14.1", "sys_platform": "linux", "platform_machine": "x86_64"}
TAGS = {Tag("py3", "none", "any"), Tag("cp314", "cp314", "manylinux_2_35_x86_64")}


def wheel(name, version="1.0", dependencies=(), extras=(), requires_python=None, tag="py3-none-any"):
    return {"name": name, "version": version, "filename": f"{name.replace('-', '_')}-{version}-{tag}.whl", "requires_dist": list(dependencies), "provides_extra": list(extras), "requires_python": requires_python, "wheel_tags": [tag]}


def check(wheels, roots):
    return closure.validate_closure(wheels, roots, ENV, TAGS)


def test_transitive_extras_and_cycle():
    wheels = [wheel("a", dependencies=("b[fast]>=1", "c")), wheel("b", extras=("fast", "other"), dependencies=("d; extra == 'fast'", "e; extra == 'other'")), wheel("c", dependencies=("b[other]",)), wheel("d", dependencies=("a",)), wheel("e")]
    result = check(wheels, ["a==1.0"])
    assert result["packages"]["b"]["extras"] == ["fast", "other"]
    assert set(result["packages"]) == {"a", "b", "c", "d", "e"}


def test_target_markers_and_exact_local_version():
    wheels = [wheel("a", dependencies=("b==2.14.0; python_version >= '3.14'", "missing; sys_platform == 'win32'")), wheel("b", version="2.14.0+rocm10.1.0", tag="cp314-cp314-manylinux_2_35_x86_64")]
    assert check(wheels, ["a", "b==2.14.0+rocm10.1.0"])["packages"]["b"]["version"] == "2.14.0+rocm10.1.0"


@pytest.mark.parametrize("wheels,roots,message", [
    ([wheel("a", dependencies=("b",))], ["a"], "Missing dependency"),
    ([wheel("a", dependencies=("b>=2",)), wheel("b")], ["a"], "Unsatisfied version"),
    ([wheel("a")], ["a[missing]"], "Unknown extra"),
    ([wheel("a"), wheel("b")], ["a"], "Unreachable wheels"),
    ([wheel("a")], ["a; sys_platform == 'win32'"], "No active root"),
    ([wheel("a")], [], "roots must"),
    ([wheel("a"), wheel("a")], ["a"], "Duplicate distribution"),
    ([wheel("a", requires_python="<3.14")], ["a"], "Requires-Python"),
    ([wheel("a", tag="cp313-cp313-manylinux_2_35_x86_64")], ["a"], "Incompatible wheel tags"),
    ([wheel("a", dependencies=("b @ https://example.com/b.whl",)), wheel("b")], ["a"], "Direct URL"),
    ([wheel("a", extras=("foo-bar", "foo_bar"))], ["a"], "Duplicate Provides-Extra"),
    ([wheel("a", version="2.14.0+rocm10.0.0")], ["a==2.14.0+rocm10.1.0"], "Unsatisfied version"),
])
def test_invalid_closure(wheels, roots, message):
    with pytest.raises(ValueError, match=message):
        check(wheels, roots)


def test_tag_mismatch():
    item = wheel("a")
    item["wheel_tags"] = ["cp314-cp314-manylinux_2_35_x86_64"]
    with pytest.raises(ValueError, match="WHEEL tag mismatch"):
        check([item], ["a"])


def test_filename_mismatch():
    item = wheel("a")
    item["filename"] = "b-1.0-py3-none-any.whl"
    with pytest.raises(ValueError, match="Filename identity mismatch"):
        check([item], ["a"])


def test_root_marker_cannot_inherit_extras_from_package_named_root():
    wheels = [wheel("root", extras=("gpu",))]
    result = check(wheels, ["root[gpu]", "missing; extra == 'gpu'"])
    assert set(result["packages"]) == {"root"}
