# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred direct native quantized GEMM checks on supported ROCm devices."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires ROCm and the corrected native candidate build",
)


@pytest.fixture
def gpu():
    def select(arches):
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            arch = props.gcnArchName.split(":", 1)[0]
            if arch in arches:
                return torch.device(f"cuda:{index}"), arch, props.multi_processor_count
        pytest.skip(f"requires one of {arches}")
    return select


RDNA = ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
        "gfx1152", "gfx1153", "gfx1170", "gfx1171", "gfx1200", "gfx1201")
FP8 = ("gfx942", "gfx950", "gfx1170", "gfx1171", "gfx1200", "gfx1201")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 3, 16])
def test_int4_tiny_tail_and_per_row_bias(gpu, dtype, m):
    from vllm import _custom_ops as ops

    device, _, cu = gpu(RDNA)
    n, k = 3, 1024
    with torch.cuda.device(device), torch.inference_mode():
        # Symmetric packed nibble 9 represents (9 - 8) = 1.
        w = torch.full((m, k // 2), -103, dtype=torch.int8, device=device)
        x = torch.full((n, k), 1 / 32, dtype=dtype, device=device)
        scales = torch.ones((m, k // 32), dtype=dtype, device=device)
        bias = torch.arange(1, n + 1, dtype=dtype, device=device).view(n, 1)
        result = ops.wvSplitK_int4_g(w, x, scales, cu, 32, None, bias)
        expected = torch.full((n, m), k / 32, dtype=dtype, device=device) + bias
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_int8_padded_weights_and_bad_grid(gpu, dtype):
    from vllm import _custom_ops as ops

    device, _, cu = gpu(RDNA)
    with torch.cuda.device(device), torch.inference_mode():
        w = torch.empty_strided((16, 256), (272, 1), dtype=torch.int8, device=device)
        w.fill_(1)
        x = torch.full((3, 256), 1 / 32, dtype=dtype, device=device)
        scales = torch.ones((16, 8), dtype=dtype, device=device)
        actual = ops.wvSplitK_int8(w, x, scales, cu, None)
        torch.testing.assert_close(actual, torch.full_like(actual, 8), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="INT8 invalid geometry"):
            ops.wvSplitK_int8(w, x, scales, 0, None)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_padded_logical_extent(gpu, dtype):
    from vllm import _custom_ops as ops

    device, arch, cu = gpu(FP8)
    fp8 = torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn
    with torch.cuda.device(device), torch.inference_mode():
        a = torch.empty_strided((3, 64), (80, 1), dtype=fp8, device=device)
        b = torch.empty_strided((16, 64), (80, 1), dtype=fp8, device=device)
        a.copy_(torch.ones(a.shape, device=device).to(fp8))
        b.copy_(torch.ones(b.shape, device=device).to(fp8))
        # No trailing padding after the final logical row.
        assert a.untyped_storage().nbytes() == 2 * 80 + 64
        assert b.untyped_storage().nbytes() == 15 * 80 + 64
        sa = torch.tensor([0.5], dtype=torch.float32, device=device)
        sb = torch.tensor([0.25], dtype=torch.float32, device=device)
        actual = ops.wvSplitKQ(b, a, dtype, sa, sb, cu, None)
        torch.testing.assert_close(actual, torch.full_like(actual, 8), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["alias", "scale_count", "shape", "offset"])
def test_fp8_rejects_bad_direct_output_or_input(gpu, case):
    device, arch, cu = gpu(FP8)
    dtype = torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn
    with torch.cuda.device(device), torch.inference_mode():
        a = torch.empty((2, 64), dtype=dtype, device=device)
        b = torch.empty((32, 64), dtype=dtype, device=device)
        out = torch.empty((2, 32), dtype=torch.float16, device=device)
        sa = torch.ones(1, dtype=torch.float32, device=device)
        sb = torch.ones_like(sa)
        if case == "alias":
            a = out.view(dtype)
        elif case == "scale_count":
            sa = torch.ones(2, dtype=torch.float32, device=device)
        elif case == "shape":
            out = out[:, :16].contiguous()
        elif case == "offset":
            b = torch.empty(32 * 64 + 1, dtype=dtype, device=device)[1:].view(32, 64)
        with pytest.raises(RuntimeError, match="wvSplitKQ"):
            torch.ops._rocm_C.wvSplitKQ(b, a, None, out, sa, sb, cu)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_swmmac_numerics_and_invalid_bias(gpu, dtype):
    from vllm import _custom_ops as ops

    device, _, cu = gpu(("gfx1200", "gfx1201"))
    with torch.cuda.device(device), torch.inference_mode():
        x = torch.full((5, 64), 1 / 32, dtype=dtype, device=device)
        w = torch.ones((17, 64), dtype=dtype, device=device)
        bias = torch.arange(5, dtype=dtype, device=device).view(5, 1)
        actual = ops.swmmac_gemm(x, w, 17, cu, bias)
        torch.testing.assert_close(actual, torch.full_like(actual, 2) + bias, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="bias must be broadcastable"):
            ops.swmmac_gemm(x, w, 17, cu, torch.ones(5, dtype=dtype, device=device))
