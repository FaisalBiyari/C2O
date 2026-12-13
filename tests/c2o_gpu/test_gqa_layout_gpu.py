# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred gfx90a numerical qualification of residual GQA rows."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires ROCm and a qualified candidate Triton environment",
)


@pytest.fixture
def device(monkeypatch):
    for name in ("C2O_ATTN_TILE", "C2O_ATTN_WARPS", "C2O_ATTN_STAGES",
                 "C2O_PREFILL_BLOCKM", "C2O_PREFILL_TILE", "C2O_PREFILL_WARPS",
                 "C2O_PREFILL_STAGES"):
        monkeypatch.delenv(name, raising=False)
    for i in range(torch.cuda.device_count()):
        arch = torch.cuda.get_device_properties(i).gcnArchName.split(":", 1)[0]
        if arch == "gfx90a":
            with torch.cuda.device(i), torch.inference_mode():
                yield torch.device(f"cuda:{i}")
            return
    pytest.skip("requires gfx90a")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group", [3, 7])
@pytest.mark.parametrize("diffkv", [False, True])
def test_gqa_multiblock_2d_and_split_k(device, monkeypatch, dtype, group, diffkv):
    from vllm.v1.attention.ops import triton_unified_attention as core
    from vllm.v1.attention.ops import triton_unified_attention_diffkv as diff

    module = diff if diffkv else core
    monkeypatch.setattr(module, "is_batch_invariant", False)
    kernel_name = "kernel_unified_attention_diffkv" if diffkv else "kernel_unified_attention"
    kernel = getattr(module, kernel_name)
    calls = []

    class Recorder:
        def __getitem__(self, grid):
            launch = kernel[grid]

            def record(**kwargs):
                calls.append((grid, kwargs["IS_3D"], kwargs["NUM_SEGMENTS_PER_SEQ"]))
                return launch(**kwargs)

            return record

    monkeypatch.setattr(module, kernel_name, Recorder())
    gen = torch.Generator().manual_seed(9137)
    qlen, seq_len, kv_heads, dim = 7, 257, 2, 64
    heads = kv_heads * group
    vdim = 32 if diffkv else dim
    blocks = (seq_len + 15) // 16
    q = (torch.randn(qlen, heads, dim, generator=gen) * 0.25).to(dtype)
    k = (torch.randn(blocks, 16, kv_heads, dim, generator=gen) * 0.25).to(dtype)
    v = (torch.randn(blocks, 16, kv_heads, vdim, generator=gen) * 0.25).to(dtype)
    k.view(-1, kv_heads, dim)[seq_len:] = float("nan")
    v.view(-1, kv_heads, vdim)[seq_len:] = float("nan")
    k_ref = k.view(-1, kv_heads, dim)[:seq_len].float().repeat_interleave(group, dim=1)
    v_ref = v.view(-1, kv_heads, vdim)[:seq_len].float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,thd->qht", q.float(), k_ref) * dim**-0.5
    allowed = torch.arange(seq_len)[None, :] <= (
        seq_len - qlen + torch.arange(qlen)[:, None]
    )
    scores.masked_fill_(~allowed[:, None, :], -float("inf"))
    kwargs = dict(q=q.to(device), k=k.to(device), v=v.to(device),
                  cu_seqlens_q=torch.tensor([0, qlen], device=device, dtype=torch.int32),
                  max_seqlen_q=qlen, seqused_k=torch.tensor([seq_len], device=device, dtype=torch.int32),
                  softmax_scale=dim**-0.5, causal=True, window_size=(-1, -1),
                  block_table=torch.arange(blocks, device=device, dtype=torch.int32).view(1, -1),
                  softcap=0.0, q_descale=None, k_descale=None, v_descale=None)
    if not diffkv:
        # Deliberately use a logical square bias with padded physical rows.
        bias = torch.zeros(qlen, qlen + 3, dtype=torch.float32)
        bias[:, :qlen] = torch.randn(qlen, qlen, generator=gen) * 0.1
        scores[:, :, seq_len - qlen:] += bias[:, None, :qlen]
        kwargs.update(max_seqlen_k=seq_len, qq_bias=bias.to(device)[:, :qlen])
    expected = torch.einsum("qht,thd->qhd", scores.softmax(-1), v_ref)
    launch = diff.unified_attention_diffkv if diffkv else core.unified_attention
    for segments in (None, 16, 256):
        out = torch.full((qlen, heads, vdim), float("nan"), dtype=dtype, device=device)
        scratch = {}
        if segments is not None:
            shape = (qlen, heads, segments)
            scratch = dict(seq_threshold_3D=32, num_par_softmax_segments=segments,
                           softmax_segm_output=torch.full((*shape, vdim), float("nan"), device=device, dtype=torch.float32),
                           softmax_segm_max=torch.full(shape, float("nan"), device=device, dtype=torch.float32),
                           softmax_segm_expsum=torch.full(shape, float("nan"), device=device, dtype=torch.float32))
        launch(out=out, **kwargs, **scratch)
        assert calls[-1][1:] == (segments is not None, segments or 1)
        torch.testing.assert_close(out.float().cpu(), expected, atol=5e-4, rtol=2e-2)
