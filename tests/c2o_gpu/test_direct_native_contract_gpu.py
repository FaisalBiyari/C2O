# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred native qualification: run only with the freshly built C2O ABI."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires ROCm GPUs and the corrected C2O native build",
)


@pytest.fixture
def gpu():
    from vllm import _custom_ops as ops

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        if getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx90a":
            with torch.cuda.device(index), torch.inference_mode():
                yield ops, index, props.multi_processor_count
            return
    pytest.skip("requires gfx90a")


def inputs(rows, features, k, dtype, device):
    # Exactly representable scaled integers keep reduction error distinct
    # from an unsupported shape, lost contribution or unwritten output.
    gen = torch.Generator().manual_seed(5917)
    x = torch.randint(-2, 3, (rows, k), generator=gen, dtype=torch.int8).to(dtype) / 32
    w = torch.randint(-2, 3, (features, k), generator=gen, dtype=torch.int8).to(dtype) / 32
    return x, w, x.to(device), w.to(device)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,features,k", [(3, 65, 512), (4, 1792, 8192)])
def test_wvsplitk_numerics(gpu, dtype, rows, features, k):
    ops, index, cu = gpu
    x, w, a, b = inputs(rows, features, k, dtype, f"cuda:{index}")
    bias = torch.arange(features, dtype=torch.float32).remainder(5).to(dtype) / 32
    actual = ops.wvSplitK(b, a, cu, bias.cuda(index))
    expected = F.linear(x.float(), w.float(), bias.float()).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_wvsplitk_large_k_fragmented_single_workgroup(gpu, dtype):
    # Run this case in a fresh process with an external watchdog; the old
    # shifted-tail model disagrees on persistent iterations for this grid.
    ops, index, _ = gpu
    x, w, a, b = inputs(3, 481, 16384, dtype, f"cuda:{index}")
    actual = ops.wvSplitK(b, a, 1, None)
    expected = F.linear(x.float(), w.float()).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("k", [8, 8192])
def test_llmm1_idle_lanes_and_full_wave_limit(gpu, dtype, k):
    ops, index, _ = gpu
    x, w, a, b = inputs(1, 16, k, dtype, f"cuda:{index}")
    actual = ops.LLMM1(b, a, 4)
    expected = F.linear(x.float(), w.float()).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["rank", "k_mismatch", "empty", "dtype", "offset",
                                  "activation_stride", "bias_shape", "bias_dtype", "cu_zero"])
def test_wvsplitk_rejects_invalid_direct_calls(gpu, case):
    ops, index, cu = gpu
    device = f"cuda:{index}"
    a = torch.ones((3, 64), dtype=torch.bfloat16, device=device)
    b = torch.ones((16, 64), dtype=a.dtype, device=device)
    bias = None
    if case == "rank":
        b = b.unsqueeze(0)
    elif case == "k_mismatch":
        a = a[:, :32].contiguous()
    elif case == "empty":
        a = a[:0]
    elif case == "dtype":
        b = b.to(torch.float16)
    elif case == "offset":
        b = torch.empty(16 * 64 + 1, device=device, dtype=a.dtype)[1:].view(16, 64)
    elif case == "activation_stride":
        a = torch.empty((3, 72), device=device, dtype=a.dtype)[:, :64]
    elif case == "bias_shape":
        bias = torch.ones(3, device=device, dtype=a.dtype)
    elif case == "bias_dtype":
        bias = torch.ones(16, device=device, dtype=torch.float32)
    elif case == "cu_zero":
        cu = 0
    with pytest.raises(RuntimeError, match="wvSplitK|dtype"):
        ops.wvSplitK(b, a, cu, bias)
    torch.cuda.synchronize(index)


@pytest.mark.parametrize("rows_per_block,m,k", [(0, 16, 64), (3, 16, 64), (4, 18, 64), (4, 16, 8200)])
def test_llmm1_rejects_invalid_direct_geometry(gpu, rows_per_block, m, k):
    ops, index, _ = gpu
    a = torch.ones((1, k), dtype=torch.bfloat16, device=f"cuda:{index}")
    b = torch.ones((m, k), dtype=a.dtype, device=a.device)
    with pytest.raises(RuntimeError, match="LLMM1 unsupported launch geometry"):
        ops.LLMM1(b, a, rows_per_block)
    torch.cuda.synchronize(index)
