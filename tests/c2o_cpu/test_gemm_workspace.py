# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU host-wrapper regression tests; accelerator launches are mocked."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2] / "vllm" / "model_executor"


@pytest.fixture
def modules(monkeypatch):
    # Import the exact source files without loading vLLM native extensions or
    # Triton. All simulated launches below are explicit CPU reference ops.
    for name in ("vllm", "vllm.model_executor", "triton", "triton.language"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    triton = sys.modules["triton"]
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.language = sys.modules["triton.language"]
    triton.language.constexpr = object()
    for env in (
        "C2O_PAD_GEMM", "C2O_SMALLM_DISPATCH", "C2O_GEMV", "C2O_SKINNY_GEMM"
    ):
        monkeypatch.setenv(env, "1")
    monkeypatch.delenv("C2O_SHAPE_CENSUS", raising=False)
    monkeypatch.delenv("C2O_SMALLM_VERBOSE", raising=False)
    device_spec = importlib.util.spec_from_file_location(
        "vllm.c2o_device", ROOT.parent / "c2o_device.py"
    )
    assert device_spec is not None and device_spec.loader is not None
    device_module = importlib.util.module_from_spec(device_spec)
    monkeypatch.setitem(sys.modules, "vllm.c2o_device", device_module)
    device_spec.loader.exec_module(device_module)
    loaded = {}
    for key in ("gemm_utils", "pad_gemm", "smm", "gemv", "skinny_gemm"):
        name = f"vllm.model_executor.c2o_{key}"
        spec = importlib.util.spec_from_file_location(name, ROOT / f"c2o_{key}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        loaded[key] = mod
    monkeypatch.setenv("C2O_SKINNY_GEMM", "0")
    return SimpleNamespace(**loaded)


class Operand:
    def __init__(self, shape, *, dtype=torch.bfloat16, device=0, contiguous=True):
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device(f"cuda:{device}")
        self.is_cuda = True
        self.contiguous = contiguous
        self.pointer = 4096

    def data_ptr(self):
        return self.pointer

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.contiguous


@pytest.mark.parametrize(
    "case",
    ["valid", "fp16", "bf16_only", "mixed_dtype", "fp32", "different_device",
     "wrong_current_device", "rdna", "missing_arch", "noncontiguous",
     "wrong_k", "rank", "empty", "overflow", "not_rocm", "cpu", "unaligned"],
)
def test_operand_gate(modules, monkeypatch, case):
    monkeypatch.setattr(torch.version, "hip", "mock")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    arch = {0: "gfx90a:sramecc+:xnack-", 1: "gfx942"}
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda index: SimpleNamespace(gcnArchName=arch[index]))
    x, w = Operand((3, 64)), Operand((16, 64))
    bf16_only = False
    if case in ("fp16", "bf16_only"):
        x.dtype = w.dtype = torch.float16
        bf16_only = case == "bf16_only"
    elif case == "mixed_dtype":
        w.dtype = torch.float16
    elif case == "fp32":
        x.dtype = w.dtype = torch.float32
    elif case == "different_device":
        w.device = torch.device("cuda:1")
    elif case == "wrong_current_device":
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    elif case == "rdna":
        arch[0] = "gfx1030"
    elif case == "missing_arch":
        arch[0] = None
    elif case == "noncontiguous":
        x.contiguous = False
    elif case == "wrong_k":
        w.shape = (16, 32)
    elif case == "rank":
        x.shape = (1, 3, 64)
    elif case == "empty":
        x.shape = (0, 64)
    elif case == "overflow":
        x.shape = (3, 65536)
        w.shape = (65536, 65536)
    elif case == "unaligned":
        w.pointer += 2
    elif case == "not_rocm":
        monkeypatch.setattr(torch.version, "hip", None)
    elif case == "cpu":
        x.is_cuda = False
    result = modules.gemm_utils.c2o_gemm_eligible(x, w, bf16_only=bf16_only)
    assert result == (case in ("valid", "fp16"))


def test_direct_helpers_reject_cpu(modules):
    x = torch.ones((3, 64), dtype=torch.bfloat16)
    w = torch.ones((16, 64), dtype=torch.bfloat16)
    assert modules.pad_gemm.pad_gemm_fast_path(x, w, None, 104) is None
    assert modules.smm.smm_gemm(x, w) is None
    assert modules.gemv.gemv_fast_path(x[:1], w) is None
    assert modules.skinny_gemm.skinny_gemm(x, w) is None


@pytest.mark.parametrize("rows", [3, 5])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_padding_owns_scratch_and_discards_extra_rows(modules, monkeypatch, rows, dtype):
    pad = modules.pad_gemm
    monkeypatch.setattr(pad, "c2o_gemm_eligible", lambda x, w: True)
    monkeypatch.setattr(pad, "c2o_native_cu_count_matches", lambda device, count: count == 104)
    buffers = []

    def linear(buf, weight, bias):
        assert bias is None
        assert buf.shape == (rows + 1, 16)
        buffers.append(buf)
        # Poison the discarded row. This checks the host slicing contract,
        # not the native GPU kernel's independence of rows.
        buf[-1].fill_(float("nan"))
        return F.linear(buf.float(), weight.float()).to(dtype)

    def native(weight, buf, cu_count, bias):
        assert cu_count == 104
        return linear(buf, weight, bias)

    monkeypatch.setattr(pad, "F", SimpleNamespace(linear=linear))
    monkeypatch.setattr(sys.modules["vllm"], "_custom_ops",
                        SimpleNamespace(wvSplitK=native), raising=False)
    x = (torch.arange(rows * 16).reshape(rows, 16) % 5).to(dtype)
    w = (torch.arange(12 * 16).reshape(12, 16) % 3).to(dtype)
    for factor in (1, 2):
        actual = pad.pad_gemm_fast_path(x * factor, w, None, 104)
        expected = F.linear((x * factor).float(), w.float()).to(dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Retain the two allocations so pointer reuse cannot obscure aliasing.
    assert len(buffers) == 2 and buffers[0].data_ptr() != buffers[1].data_ptr()
    assert pad.pad_gemm_fast_path(x, w, torch.ones(12, dtype=dtype), 104) is None
    assert pad.pad_gemm_fast_path(x, w, None, 0) is None
    if rows == 3:
        assert pad.pad_gemm_fast_path(x, w, None, 110) is None
    assert len(buffers) == 2


@pytest.mark.parametrize("splits", [1, 2, 3])
def test_smallm_owns_and_initializes_workspace(modules, monkeypatch, splits):
    smm = modules.smm
    monkeypatch.setattr(smm, "c2o_gemm_eligible", lambda *args, **kwargs: True)
    monkeypatch.setattr(smm, "TRI_TABLE", {(16, 24): {3: (16, 16, splits, 1)}})
    buffers = []

    class Kernel:
        def __getitem__(self, grid):
            assert grid == (1, splits)

            def launch(x, w, out, ws, m, n, k, *strides, **kwargs):
                assert kwargs["KSPLITS"] == splits
                assert (m, n, k) == (3, 16, 24)
                if splits == 1:
                    assert out.dtype == torch.bfloat16
                    buffers.append(out)
                    out.copy_(F.linear(x.float(), w.float()))
                else:
                    assert out is ws and ws.dtype == torch.float32
                    assert torch.count_nonzero(ws).item() == 0
                    buffers.append(ws)
                    for a, b in zip(x.chunk(splits, 1), w.chunk(splits, 1)):
                        ws.add_(F.linear(a.float(), b.float()))
            return launch

    monkeypatch.setattr(smm, "_smm_kernel", Kernel())
    x = (torch.arange(72).reshape(3, 24) % 5).to(torch.bfloat16)
    w = (torch.arange(384).reshape(16, 24) % 3).to(torch.bfloat16)
    for factor in (1, 2):
        actual = smm.smm_gemm(x * factor, w)
        expected = F.linear((x * factor).float(), w.float()).to(torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(buffers) == 2 and buffers[0].data_ptr() != buffers[1].data_ptr()


@pytest.mark.parametrize("k,block,splits", [(320, 128, 3), (257, 64, 8),
                                            (5120, 128, 8), (17, 32, 3)])
def test_split_mask_covers_each_k_exactly_once(k, block, splits):
    # Evaluate the exact mask expression from the committed Triton source
    # with CPU tensors. This is not a Triton compilation or GPU launch.
    tree = ast.parse((ROOT / "c2o_smm.py").read_text())
    mask = next(node.value for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "mk" for t in node.targets))
    code = compile(ast.Expression(mask), "split-mask", "eval")
    counts = torch.zeros(k, dtype=torch.int64)
    k_per = (k + splits - 1) // splits
    for pid in range(splits):
        k0 = pid * k_per
        for tile in range((k_per + block - 1) // block):
            offs = k0 + tile * block + torch.arange(block)
            keep = eval(code, {"__builtins__": {}},
                        {"offs_kg": offs, "K": k, "k0": k0, "K_PER": k_per})
            counts[offs[keep.flatten()]] += 1
    assert torch.equal(counts, torch.ones_like(counts))
