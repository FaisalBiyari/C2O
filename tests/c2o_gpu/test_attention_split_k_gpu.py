# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred gfx90a split-KV numerical and fallback qualification."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires gfx90a and the corrected candidate Triton environment",
)


@pytest.fixture
def device(monkeypatch):
    for name in ("C2O_ATTN_TILE", "C2O_ATTN_WARPS", "C2O_ATTN_STAGES",
                 "C2O_PREFILL_BLOCKM", "C2O_PREFILL_TILE", "C2O_PREFILL_WARPS",
                 "C2O_PREFILL_STAGES"):
        monkeypatch.delenv(name, raising=False)
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        if getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx90a":
            with torch.cuda.device(index), torch.inference_mode():
                yield torch.device(f"cuda:{index}")
            return
    pytest.skip("requires gfx90a")


class LaunchRecorder:
    """Observe the actual launch, then delegate to the real Triton kernel."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.calls = []

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def record(**kwargs):
            self.calls.append((grid, kwargs["IS_3D"], kwargs["NUM_SEGMENTS_PER_SEQ"]))
            return launch(**kwargs)

        return record


def operands(device, dtype, seq_len, query_len, v_head_size=64):
    gen = torch.Generator(device="cpu").manual_seed(16213)
    blocks = (seq_len + 15) // 16
    q = (torch.randn(query_len, 4, 64, generator=gen) * 0.25).to(dtype)
    k = (torch.randn(blocks, 16, 1, 64, generator=gen) * 0.25).to(dtype)
    v = (torch.randn(blocks, 16, 1, v_head_size, generator=gen) * 0.25).to(dtype)
    # Poison unused last-page slots: they must never enter the result.
    k.view(-1, 64)[seq_len:] = float("nan")
    v.view(-1, v_head_size)[seq_len:] = float("nan")
    return (q, k, v), dict(
        q=q.to(device), k=k.to(device), v=v.to(device),
        cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32, device=device),
        max_seqlen_q=query_len,
        seqused_k=torch.tensor([seq_len], dtype=torch.int32, device=device),
        softmax_scale=64**-0.5, causal=True,
        block_table=torch.arange(blocks, dtype=torch.int32, device=device).view(1, -1),
        softcap=0.0, q_descale=None, k_descale=None, v_descale=None,
    )


def reference(q, k, v, seq_len, window):
    q = q.float()
    k = k.view(-1, k.shape[-1])[:seq_len].float()
    v = v.view(-1, v.shape[-1])[:seq_len].float()
    pos = seq_len - q.shape[0] + torch.arange(q.shape[0])
    keys = torch.arange(seq_len)
    allowed = keys[None, :] <= pos[:, None]
    if window:
        allowed &= keys[None, :] > pos[:, None] - window
    scores = torch.einsum("qhd,td->qht", q, k) * (64**-0.5)
    scores.masked_fill_(~allowed[:, None, :], -float("inf"))
    return torch.einsum("qht,td->qhd", scores.softmax(-1), v)


def scratch(device, rows, segments, pad):
    return dict(
        seq_threshold_3D=8, num_par_softmax_segments=segments,
        softmax_segm_output=torch.full((rows, 4, segments, pad), float("nan"), device=device, dtype=torch.float32),
        softmax_segm_max=torch.full((rows, 4, segments), float("nan"), device=device, dtype=torch.float32),
        softmax_segm_expsum=torch.full((rows, 4, segments), float("nan"), device=device, dtype=torch.float32),
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seq_len,query_len,window", [
    (17, 1, 0), (4097, 1, 512), (8193, 3, 0), (32769, 1, 0),
])
def test_16_256_and_2d_against_reference(device, monkeypatch, dtype, seq_len, query_len, window):
    from vllm.v1.attention.ops import triton_unified_attention as module

    monkeypatch.setattr(module, "is_batch_invariant", False)
    recorder = LaunchRecorder(module.kernel_unified_attention)
    monkeypatch.setattr(module, "kernel_unified_attention", recorder)
    host, kwargs = operands(device, dtype, seq_len, query_len)
    expected = reference(*host, seq_len, window)
    kwargs.update(max_seqlen_k=seq_len, window_size=(window - 1, 0) if window else (-1, -1))
    for segments in (16, 256, None):
        out = torch.full_like(kwargs["q"], float("nan"))
        buffers = scratch(device, query_len, segments, 64) if segments else {}
        module.unified_attention(out=out, **kwargs, **buffers)
        grid, split, count = recorder.calls[-1]
        assert split is (segments is not None)
        assert len(grid) == (3 if split else 2)
        assert count == (segments or 1)
        torch.testing.assert_close(out.float().cpu(), expected, atol=5e-4, rtol=2e-2)


@pytest.mark.parametrize("malformed", ["short_partial", "overlap_scalars"])
def test_incompatible_scratch_falls_back_without_writing(device, monkeypatch, malformed):
    from vllm.v1.attention.ops import triton_unified_attention as module

    monkeypatch.setattr(module, "is_batch_invariant", False)
    recorder = LaunchRecorder(module.kernel_unified_attention)
    monkeypatch.setattr(module, "kernel_unified_attention", recorder)
    host, kwargs = operands(device, torch.bfloat16, 129, 3)
    expected = reference(*host, 129, 0)
    buffers = scratch(device, 3, 256, 64)
    if malformed == "short_partial":
        buffers["softmax_segm_output"] = buffers["softmax_segm_output"][:2]
    else:
        buffers["softmax_segm_expsum"] = buffers["softmax_segm_max"]
    out = torch.empty_like(kwargs["q"])
    module.unified_attention(out=out, max_seqlen_k=129, window_size=(-1, -1), **kwargs, **buffers)
    assert recorder.calls[-1][1:] == (False, 1)
    for name in ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"):
        assert buffers[name].isnan().all().item()
    torch.testing.assert_close(out.float().cpu(), expected, atol=5e-4, rtol=2e-2)


@pytest.mark.parametrize("v_head_size", [32, 128])
def test_diffkv_uses_actual_value_head_scratch(device, monkeypatch, v_head_size):
    from vllm.v1.attention.ops import triton_unified_attention_diffkv as module

    monkeypatch.setattr(module, "is_batch_invariant", False)
    recorder = LaunchRecorder(module.kernel_unified_attention_diffkv)
    monkeypatch.setattr(module, "kernel_unified_attention_diffkv", recorder)
    host, kwargs = operands(device, torch.bfloat16, 513, 3, v_head_size)
    expected = reference(*host, 513, 0)
    for segments in (16, 256):
        out = torch.full((3, 4, v_head_size), float("nan"), device=device, dtype=torch.bfloat16)
        buffers = scratch(device, 3, segments, v_head_size)
        module.unified_attention_diffkv(out=out, window_size=(-1, -1), **kwargs, **buffers)
        assert recorder.calls[-1][1:] == (True, segments)
        torch.testing.assert_close(out.float().cpu(), expected, atol=5e-4, rtol=2e-2)
