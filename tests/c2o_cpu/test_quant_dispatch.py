# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mocked accelerator metadata for the real host eligibility policy."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "quant", Path(__file__).resolve().parents[2] / "vllm/model_executor/c2o_quant_utils.py"
)
assert SPEC is not None and SPEC.loader is not None
quant = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quant)


class Tensor:
    def __init__(self, shape, dtype, device=1, stride=None, ptr=4096):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device(f"cuda:{device}")
        self._stride = stride if stride is not None else tuple(
            __import__("math").prod(shape[i + 1:]) for i in range(len(shape))
        )
        self.ptr = ptr

    def stride(self, i=None):
        return self._stride if i is None else self._stride[i]

    def data_ptr(self):
        return self.ptr

    def numel(self):
        return __import__("math").prod(self.shape)

    def element_size(self):
        return torch.empty((), dtype=self.dtype).element_size()

    def is_contiguous(self):
        return self._stride == tuple(__import__("math").prod(self.shape[i + 1:]) for i in range(self.ndim))


@pytest.fixture(autouse=True)
def devices(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "mock")
    archs = {0: "gfx90a", 1: "gfx942:sramecc+:xnack-", 2: "gfx1201", 3: "gfx1151", 4: "gfx1250"}
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(gcnArchName=archs[i]))
    platform = ModuleType("vllm.utils.platform_utils")
    platform.num_compute_units = lambda i: {0: 104, 1: 228, 2: 64, 3: 40}[i]
    monkeypatch.setitem(sys.modules, platform.__name__, platform)
    quant._arch.cache_clear()
    yield
    quant._arch.cache_clear()


def fp8(device=1):
    dtype = torch.float8_e4m3fnuz if device == 1 else torch.float8_e4m3fn
    return [Tensor((3, 64), dtype, device, (80, 1)), Tensor((16, 64), dtype, device, (80, 1)),
            torch.bfloat16, Tensor((1,), torch.float32, device), Tensor((1,), torch.float32, device), None]


@pytest.mark.parametrize("device,expected", [(0, None), (1, 228), (2, 64), (4, None)])
def test_fp8_actual_device_cu_count(device, expected):
    assert quant.fp8_native_cu_count(*fp8(device)) == expected


@pytest.mark.parametrize("case", ["unaligned", "bad_scale", "wrong_dtype", "wrong_device", "bad_bias", "stride", "overflow"])
def test_fp8_invalid_native_layout(case):
    args = fp8()
    if case == "unaligned":
        args[0].ptr += 1
    elif case == "bad_scale":
        args[3].shape = (2,)
    elif case == "wrong_dtype":
        args[0].dtype = torch.float8_e4m3fn
    elif case == "wrong_device":
        args[4].device = torch.device("cuda:0")
    elif case == "bad_bias":
        args[5] = Tensor((3,), torch.bfloat16)
    elif case == "stride":
        args[1]._stride = (63, 1)
    elif case == "overflow":
        args[1].shape = (2**30, 64)
    assert quant.fp8_native_cu_count(*args) is None


def test_swmmac_and_rdna_architecture_selection():
    for device, expected in ((0, False), (2, True), (4, False)):
        x = Tensor((5, 64), torch.float16, device)
        w = Tensor((16, 64), torch.float16, device)
        assert quant.swmmac_native_eligible(x, w, None, 64) is expected
        x.ptr += 2
        assert not quant.swmmac_native_eligible(x, w, None, 64)


@pytest.mark.parametrize("bits", [4, 8])
def test_packed_padded_weights_and_invalid_layout(bits):
    x = Tensor((3, 64), torch.bfloat16, 3)
    w = Tensor((16, 32 if bits == 4 else 64), torch.int8, 3, (80, 1))
    scale = Tensor((16, 2), torch.bfloat16, 3)
    kwargs = dict(bits=bits, group_size=32)
    assert quant.packed_native_eligible(x, w, scale, None, 40, **kwargs)
    w.ptr += 1
    assert not quant.packed_native_eligible(x, w, scale, None, 40, **kwargs)
    w.ptr -= 1
    assert not quant.packed_native_eligible(x, w, scale, None, 0, **kwargs)
    x.device = torch.device("cuda:4")
    w.device = scale.device = x.device
    assert not quant.packed_native_eligible(x, w, scale, None, 40, **kwargs)


def test_packed_wide_int4_and_zero_point_layout():
    x = Tensor((8, 64), torch.bfloat16, 3)
    w = Tensor((16, 8), torch.int32, 3)
    scale = Tensor((16, 2), torch.bfloat16, 3, (4, 1))
    zp = Tensor((2, 2), torch.int32, 3, (4, 1))
    assert quant.packed_native_eligible(x, w, scale, None, 40, bits=4, group_size=32, zp=zp)
    zp._stride = (2, 1)
    assert not quant.packed_native_eligible(x, w, scale, None, 40, bits=4, group_size=32, zp=zp)
