# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU policy/dispatch regression; native operators are explicit test doubles."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2] / "vllm"


@pytest.fixture
def policy(monkeypatch):
    for name in ("vllm", "vllm.model_executor", "vllm.platforms"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    for name, path in (
        ("vllm.c2o_device", ROOT / "c2o_device.py"),
        ("vllm.model_executor.c2o_gemm_utils", ROOT / "model_executor/c2o_gemm_utils.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(gcnArchName="gfx90a" if i == 1 else "gfx942"))
    return sys.modules["vllm.model_executor.c2o_gemm_utils"]


class Operand:
    def __init__(self, shape, *, dtype=torch.bfloat16, device=1, contiguous=True, ptr=4096):
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device(f"cuda:{device}")
        self.is_cuda = True
        self._contiguous = contiguous
        self.ptr = ptr

    def dim(self):
        return len(self.shape)

    def data_ptr(self):
        return self.ptr

    def is_contiguous(self):
        return self._contiguous

    def size(self, index):
        return self.shape[index]

    def numel(self):
        import math

        return math.prod(self.shape)

    def element_size(self):
        return 2

    def reshape(self, *shape):
        return self

    def contiguous(self):
        return self


@pytest.mark.parametrize("shape", [(16,), (1,)])
def test_vector_bias(policy, shape):
    x, w = Operand((3, 64)), Operand((16, 64))
    assert policy.c2o_native_skinny_eligible(x, w, Operand(shape))


@pytest.mark.parametrize("case", ["wrong_bias_shape", "bias_rank", "bias_dtype", "bias_device", "bias_stride", "bad_k", "empty_k", "overflow", "weight_offset", "other_device", "mixed_dtype", "rank", "stride"])
def test_rejected_native_contract(policy, case):
    x, w, bias = Operand((3, 64)), Operand((16, 64)), None
    if case == "wrong_bias_shape":
        bias = Operand((3,))
    elif case == "bias_rank":
        bias = Operand((3, 16))
    elif case == "bias_dtype":
        bias = Operand((16,), dtype=torch.float32)
    elif case == "bias_device":
        bias = Operand((16,), device=0)
    elif case == "bias_stride":
        bias = Operand((16,), contiguous=False)
    elif case == "bad_k":
        x.shape, w.shape = (3, 63), (16, 63)
    elif case == "empty_k":
        x.shape, w.shape = (3, 0), (16, 0)
    elif case == "overflow":
        x.shape, w.shape = (3, 65536), (65536, 65536)
    elif case == "weight_offset":
        w.ptr += 2
    elif case == "other_device":
        w.device = torch.device("cuda:0")
    elif case == "mixed_dtype":
        w.dtype = torch.float16
    elif case == "rank":
        x.shape = (1, 3, 64)
    elif case == "stride":
        x._contiguous = False
    assert not policy.c2o_native_skinny_eligible(x, w, bias)


@pytest.mark.parametrize("count,valid", [(104, True), (0, False), (-1, False), (True, False), (104.0, False), ((2**31 - 1) // 128, True), (2**31 // 128, False)])
def test_cu_stride_bounds(policy, count, valid):
    assert policy.c2o_valid_cu_count(count) is valid



def test_direct_native_cu_count_matches_device(policy, monkeypatch):
    platform = ModuleType("vllm.utils.platform_utils")
    platform.num_compute_units = lambda index: {0: 110, 1: 104}[index]
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    assert policy.c2o_native_cu_count_matches(torch.device("cuda:1"), 104)
    assert not policy.c2o_native_cu_count_matches(torch.device("cuda:1"), 110)
    assert not policy.c2o_native_cu_count_matches(torch.device("cuda:1"), 0)
    assert not policy.c2o_native_cu_count_matches(torch.device("cpu"), 104)

def test_actual_dispatch_uses_operand_device_and_fallback(policy, monkeypatch):
    # Compile only the committed function, with explicit replacements for
    # upstream platform and accelerator operations. This is not a full import.
    source = ROOT / "model_executor/layers/utils.py"
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "rocm_unquantized_gemm_impl")
    platform = ModuleType("vllm.platforms.rocm")
    for name in ("on_gfx1x", "on_gfx11", "on_gfx950", "on_rdna4"):
        setattr(platform, name, lambda: False)
    platform.on_gfx9 = lambda: True
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    gemv = ModuleType("vllm.model_executor.c2o_gemv")
    gemv.gemv_fast_path = lambda *_: None
    monkeypatch.setitem(sys.modules, gemv.__name__, gemv)
    dispatch = ModuleType("vllm.model_executor.c2o_smallm_dispatch")
    dispatch.backend_for = lambda *_: "wvK"
    monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    monkeypatch.setattr(sys.modules["vllm.model_executor"], "c2o_smallm_dispatch", dispatch, raising=False)
    calls = []
    def units(index):
        calls.append(("cu", index))
        return 104
    def native(weight, x, count, bias):
        calls.append(("native", count, bias))
        return Operand((x.shape[0], weight.shape[0]))
    def linear(*args):
        calls.append(("generic",))
        return "fallback"
    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    env = dict(torch=torch, envs=SimpleNamespace(VLLM_BATCH_INVARIANT=False, VLLM_ROCM_USE_SKINNY_GEMM=True),
               num_compute_units=units, wvsplitkrc_dispatch=lambda *_: (1, False),
               use_aiter_triton_gemm=lambda *_: False, lmhead_skinny_guard_permits=lambda *_: True,
               ops=SimpleNamespace(wvSplitK=native), rocm_aiter_ops=SimpleNamespace(is_tgemm_enabled=lambda: False))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), env)
    run = env[node.name]
    x, w = Operand((3, 64)), Operand((16, 64))
    assert run(x, w).shape == (3, 16)
    assert calls == [("cu", 1), ("native", 104, None)]
    calls.clear()
    assert run(x, w, Operand((3,))) == "fallback"
    assert calls == [("generic",)]
    calls.clear()
    x.ptr += 2
    assert run(x, w) == "fallback"
    assert calls == [("generic",)]
