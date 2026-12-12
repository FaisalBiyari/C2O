# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real CDNA2 qualification; requires the matching upstream ROCm build."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires ROCm GPUs and a compatible vLLM native build",
)


def gfx90a_devices():
    return [
        index for index in range(torch.cuda.device_count())
        if getattr(torch.cuda.get_device_properties(index), "gcnArchName", "")
        .split(":", 1)[0] == "gfx90a"
    ]


@pytest.fixture
def case(request, monkeypatch):
    devices = gfx90a_devices()
    if not devices:
        pytest.skip("requires a gfx90a GPU")
    from vllm.model_executor import c2o_pad_gemm, c2o_smm

    monkeypatch.setattr(c2o_pad_gemm, "_ENABLED", True)
    monkeypatch.setattr(c2o_pad_gemm, "_CENSUS_PATH", None)
    monkeypatch.setattr(c2o_smm, "ENABLED", True)
    monkeypatch.setenv("C2O_SKINNY_GEMM", "0")
    monkeypatch.setenv("C2O_SMALLM_VERBOSE", "0")
    mode = request.param
    rows = {"pad3": 3, "pad5": 5, "split8": 4}[mode]

    def call(x, w):
        if mode == "split8":
            y = c2o_smm.smm_gemm(x, w)
        else:
            cu = torch.cuda.get_device_properties(x.device).multi_processor_count
            y = c2o_pad_gemm.pad_gemm_fast_path(x, w, None, cu)
        assert y is not None, "expected the tuned path to engage"
        assert y.shape == (rows, 1792) and y.dtype == x.dtype
        return y

    return devices, rows, call


def operands(rows):
    generator = torch.Generator().manual_seed(4801 + rows)
    x = torch.randn(rows, 5120, generator=generator) * 0.05
    w = torch.randn(1792, 5120, generator=generator) * 0.05
    return x.to(torch.bfloat16), w.to(torch.bfloat16)


def check(y, x_cpu, w_cpu):
    expected = F.linear(x_cpu.float(), w_cpu.float()).to(torch.bfloat16)
    assert y.dtype == expected.dtype
    torch.testing.assert_close(y.cpu(), expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("case", ["pad3", "pad5", "split8"], indirect=True)
def test_same_shape_concurrent_streams(case):
    devices, rows, call = case
    x, w = operands(rows)
    with torch.cuda.device(devices[0]), torch.inference_mode():
        stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
        base = torch.cuda.current_stream()
        w_gpu = w.cuda()
        a_gpu, b_gpu = x.cuda(), (-2 * x).cuda()
        stream_a.wait_stream(base)
        stream_b.wait_stream(base)
        outputs = []
        for _ in range(8):
            with torch.cuda.stream(stream_a):
                outputs.append((call(a_gpu, w_gpu), x))
            with torch.cuda.stream(stream_b):
                outputs.append((call(b_gpu, w_gpu), -2 * x))
        stream_a.synchronize()
        stream_b.synchronize()
        for y, input_cpu in outputs:
            check(y, input_cpu, w)


@pytest.mark.parametrize("case", ["pad3", "pad5", "split8"], indirect=True)
def test_independent_graphs_replay_and_reset(case):
    devices, rows, call = case
    x, w = operands(rows)
    with torch.cuda.device(devices[0]), torch.inference_mode():
        w_gpu = w.cuda()
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        inputs = [x.cuda(), (-x).cuda()]
        base = torch.cuda.current_stream()
        graphs, outputs = [], []
        for stream, static_x in zip(streams, inputs):
            stream.wait_stream(base)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    call(static_x, w_gpu)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            # Distinct graph pools: sharing a pool between concurrently
            # replayed graphs is outside PyTorch's ownership contract.
            with torch.cuda.graph(graph, stream=stream):
                out = call(static_x, w_gpu)
            graphs.append(graph)
            outputs.append(out)
        for scale in (1, 2, -1, 3):
            host_inputs = [scale * x, -scale * x]
            copies = [host.cuda() for host in host_inputs]
            for stream, static_x, copy, graph in zip(streams, inputs, copies, graphs):
                stream.wait_stream(base)
                with torch.cuda.stream(stream):
                    static_x.copy_(copy)
                    graph.replay()
            for stream in streams:
                stream.synchronize()
            for output, host in zip(outputs, host_inputs):
                check(output, host, w)


@pytest.mark.parametrize("case", ["pad3", "pad5", "split8"], indirect=True)
def test_same_shape_on_multiple_devices(case):
    devices, rows, call = case
    if len(devices) < 2:
        pytest.skip("requires two gfx90a devices in one process")
    x, w = operands(rows)
    outputs = []
    for index, scale in ((devices[0], 1), (devices[1], 2), (devices[0], -1)):
        with torch.cuda.device(index), torch.inference_mode():
            host = scale * x
            x_gpu, w_gpu = host.cuda(), w.cuda()
            y = call(x_gpu, w_gpu)
            assert y.device.index == index
            torch.cuda.synchronize(index)
            outputs.append((y, host))
    for y, host in outputs:
        check(y, host, w)
